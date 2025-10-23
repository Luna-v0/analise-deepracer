#!/usr/bin/env python3
"""
Script para processar vídeos do DeepRacer aplicando análise visual GradCAM.
Gera vídeos lado a lado: original | heatmap

Uso:
    python process_videos_gradcam.py
"""

import json
import os
import glob
import shutil
import subprocess
from pathlib import Path

import numpy as np
import cv2
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

from deepracer.model import load_session, rgb2gray
from tqdm import tqdm

# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

# Configuração do modelo
MODEL_NAME = 'miracle'
MODEL_FOLDER = 'logs/miracle'
MODEL_PATH = os.path.join(MODEL_FOLDER, 'model')

# Pasta de vídeos de entrada e saída
VIDEO_INPUT_DIR = 'videos'
VIDEO_OUTPUT_DIR = os.path.join(VIDEO_INPUT_DIR, 'processed')

# ============================================================================
# FUNÇÕES AUXILIARES
# ============================================================================

def find_model_file(model_path):
    """Retorna o arquivo de modelo (.pb) disponível no diretório.

    Dá preferência ao nome padrão `model.pb`. Caso existam múltiplos checkpoints
    numerados (`model_<iter>.pb`), retorna o de maior iteração.
    """
    model_files = glob.glob(os.path.join(model_path, '*.pb'))
    if not model_files:
        raise FileNotFoundError(f"Nenhum arquivo .pb encontrado em {model_path}")

    # Primeiro, procurar pelo nome padrão `model.pb`
    for model_file in model_files:
        if os.path.basename(model_file) == 'model.pb':
            return model_file, None

    # Caso não exista `model.pb`, selecionar o maior checkpoint numerado
    checkpoints = []
    for model_file in model_files:
        basename = os.path.basename(model_file)
        if basename.startswith('model_') and basename.endswith('.pb'):
            try:
                iteration = int(basename.replace('model_', '').replace('.pb', ''))
            except ValueError:
                continue
            checkpoints.append((iteration, model_file))

    if not checkpoints:
        raise ValueError(
            "Nenhum modelo válido encontrado. Esperado `model.pb` ou `model_<iter>.pb`."
        )

    checkpoints.sort(reverse=True)
    iteration, model_file = checkpoints[0]
    return model_file, iteration


def load_model_metadata(model_path):
    """Carrega metadados do modelo."""
    metadata_path = os.path.join(model_path, 'model_metadata.json')

    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"model_metadata.json não encontrado em {model_path}")

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    return metadata


def get_sensor_type(metadata):
    """Extrai o tipo de sensor (excluindo LIDAR)."""
    sensors = [s for s in metadata['sensor'] if s != 'LIDAR']
    if not sensors:
        raise ValueError("Nenhum sensor de câmera encontrado nos metadados")
    return sensors[0]


# Cache para evitar recriar operações GradCAM a cada frame
_GRADCAM_CACHE = {}


def get_gradcam_ops(session, model_out, sensor, num_actions):
    """Cria (ou reutiliza) os nós necessários para calcular o GradCAM."""
    cache_key = (id(session), sensor, num_actions)
    cached = _GRADCAM_CACHE.get(cache_key)

    if cached is None:
        graph = session.graph
        with graph.as_default():
            category_ph = tf.placeholder(tf.int32, shape=(), name=f'gradcam_category_{sensor.lower()}')
            one_hot = tf.one_hot(category_ph, num_actions, name=f'gradcam_one_hot_{sensor.lower()}')
            loss = tf.reduce_sum(tf.multiply(model_out[0], one_hot), name=f'gradcam_loss_{sensor.lower()}')
            conv_output = graph.get_tensor_by_name(
                f'main_level/agent/main/online/network_1/{sensor}/Conv2d_4/Conv2D:0'
            )
            grads = tf.gradients(loss, conv_output)[0]

        cached = {
            'category_ph': category_ph,
            'conv_output': conv_output,
            'grads': grads,
        }
        _GRADCAM_CACHE[cache_key] = cached

    return cached


def compute_gradcam_overlay(session, obs_tensor, model_out, frame, sensor, category_index, num_actions):
    """Gera o heatmap GradCAM sobreposto ao frame original."""
    ops = get_gradcam_ops(session, model_out, sensor, num_actions)

    img_arr = np.array(frame)
    img_arr = rgb2gray(img_arr)
    img_arr = np.expand_dims(img_arr, axis=2)
    img_arr = img_arr.astype(np.float32)

    feed_dict = {
        obs_tensor: [img_arr],
        ops['category_ph']: category_index,
    }

    conv_output, grads_val = session.run(
        [ops['conv_output'], ops['grads']],
        feed_dict=feed_dict
    )

    weights = np.mean(grads_val, axis=(1, 2))
    cams = np.sum(weights * conv_output, axis=3)
    cam = cams[0]

    im_h, im_w = frame.shape[:2]
    cam = cv2.resize(cam, (im_w, im_h))
    cam = np.maximum(cam, 0)

    if cam.max() > 0:
        heatmap = cam / cam.max()
    else:
        heatmap = cam

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap_color, 0.7, frame, 0.3, 0)

    return overlay


def process_frame(model, obs, model_out, frame, sensor, num_actions):
    """
    Processa um frame aplicando GradCAM.

    Returns:
        original_frame: Frame original redimensionado
        heatmap: Heatmap GradCAM sobreposto no frame
    """
    # Redimensionar para o tamanho esperado pelo modelo
    img = cv2.resize(frame, dsize=(160, 120), interpolation=cv2.INTER_CUBIC)

    # Gerar heatmap GradCAM
    heatmap = compute_gradcam_overlay(
        model,
        obs,
        model_out,
        img,
        sensor,
        category_index=0,
        num_actions=num_actions
    )

    return img, heatmap


def create_side_by_side(frame_left, frame_right, text_left="Original", text_right="GradCAM"):
    """
    Cria uma imagem lado a lado com dois frames.
    """
    # Garantir que ambos os frames tenham a mesma altura
    h1, w1 = frame_left.shape[:2]
    h2, w2 = frame_right.shape[:2]

    # Usar a altura maior
    max_height = max(h1, h2)

    # Redimensionar se necessário
    if h1 != max_height:
        aspect = w1 / h1
        frame_left = cv2.resize(frame_left, (int(max_height * aspect), max_height))
    if h2 != max_height:
        aspect = w2 / h2
        frame_right = cv2.resize(frame_right, (int(max_height * aspect), max_height))

    # Adicionar texto nos frames
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    font_color = (255, 255, 255)
    font_thickness = 2

    frame_left_copy = frame_left.copy()
    frame_right_copy = frame_right.copy()

    cv2.putText(frame_left_copy, text_left, (10, 30), font, font_scale, font_color, font_thickness)
    cv2.putText(frame_right_copy, text_right, (10, 30), font, font_scale, font_color, font_thickness)

    # Concatenar horizontalmente
    combined = np.hstack([frame_left_copy, frame_right_copy])

    return combined


def _create_video_writer(path, fps, frame_size):
    """Tenta criar um VideoWriter usando codecs compatíveis."""
    preferred_codecs = ['mp4v', 'avc1']
    attempted = []

    for codec in preferred_codecs:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, fps, frame_size)
        if writer.isOpened():
            print(f"   Codec selecionado: {codec}")
            return writer, codec
        attempted.append(codec)
        writer.release()

    # Como fallback finais, tentar codecs amplamente disponíveis
    for codec in ['XVID', 'MJPG']:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, fps, frame_size)
        if writer.isOpened():
            print(f"   ⚠️  Codecs mp4v/avc1 indisponíveis; usando {codec}.")
            return writer, codec
        attempted.append(codec)
        writer.release()

    raise RuntimeError(
        "Não foi possível inicializar o VideoWriter. Codecs testados: " + ", ".join(attempted)
    )


def _transcode_with_ffmpeg(path):
    """Transcodifica o vídeo gerado para H.264 usando ffmpeg, se disponível."""
    ffmpeg_bin = shutil.which('ffmpeg')
    if not ffmpeg_bin:
        print("   ⚠️  ffmpeg não encontrado; mantendo codec original.")
        return False

    tmp_path = str(Path(path).with_suffix('.tmp.mp4'))
    cmd = [
        ffmpeg_bin,
        '-y',
        '-loglevel', 'error',
        '-i', path,
        '-an',
        '-c:v', 'libx264',
        '-preset', 'veryfast',
        '-crf', '23',
        '-movflags', '+faststart',
        tmp_path,
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode == 0:
        os.replace(tmp_path, path)
        print("   ✅ Vídeo recodificado para H.264 (libx264).")
        return True

    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    stderr = result.stderr.decode().strip()
    if stderr:
        print(f"   ⚠️  Falha ao recodificar com ffmpeg: {stderr}")
    else:
        print("   ⚠️  Falha desconhecida ao recodificar com ffmpeg.")
    return False


def process_video(video_path, model, obs, model_out, sensor_type, num_actions, output_path):
    """
    Processa um vídeo inteiro aplicando GradCAM em cada frame.
    """
    print(f"\n📹 Processando: {os.path.basename(video_path)}")

    # Abrir vídeo de entrada
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Não foi possível abrir o vídeo: {video_path}")

    # Obter propriedades do vídeo
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if fps <= 1e-3:
        fps = 30.0
    fps = float(fps)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"   FPS: {fps}, Total de frames: {frame_count}")

    # Preparar vídeo de saída
    # Vamos criar um vídeo temporário para determinar o tamanho
    ret, first_frame = cap.read()
    if not ret:
        raise ValueError("Não foi possível ler o primeiro frame")

    # Processar primeiro frame para determinar tamanho
    original_resized, heatmap = process_frame(
        model,
        obs,
        model_out,
        first_frame,
        sensor_type,
        num_actions
    )
    combined_frame = create_side_by_side(original_resized, heatmap)

    output_height, output_width = combined_frame.shape[:2]

    # Resetar vídeo
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Criar escritor de vídeo
    out, writer_codec = _create_video_writer(output_path, fps, (output_width, output_height))

    print(f"   Dimensões de saída: {output_width}x{output_height}")
    print(f"   Processando frames...")

    # Processar todos os frames
    with tqdm(total=frame_count, desc="   Progresso") as pbar:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Processar frame
            original_resized, heatmap = process_frame(
                model,
                obs,
                model_out,
                frame,
                sensor_type,
                num_actions
            )

            # Criar frame combinado
            combined = create_side_by_side(original_resized, heatmap)
            combined = np.clip(combined, 0, 255).astype(np.uint8, copy=False)

            # Escrever no vídeo de saída
            out.write(combined)

            pbar.update(1)

    # Liberar recursos
    cap.release()
    out.release()

    if writer_codec != 'avc1':
        _transcode_with_ffmpeg(output_path)
    print(f"   ✅ Vídeo salvo: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 80)
    print("🎥 PROCESSADOR DE VÍDEOS COM ANÁLISE GRADCAM")
    print("=" * 80)

    # Criar diretório de saída
    os.makedirs(VIDEO_OUTPUT_DIR, exist_ok=True)

    # Carregar metadados do modelo
    print(f"\n📂 Carregando modelo: {MODEL_NAME}")
    metadata = load_model_metadata(MODEL_PATH)
    model_file, iteration = find_model_file(MODEL_PATH)
    sensor = get_sensor_type(metadata)

    if iteration is not None:
        print(f"   Usando modelo da iteração: {iteration}")
    print(f"   Arquivo: {os.path.basename(model_file)}")
    print(f"   Sensor: {sensor}")

    action_space = metadata.get('action_space', [])
    if not isinstance(action_space, list):
        raise ValueError("O modelo informado não possui action_space discreto.")

    num_actions = len(action_space)
    print(f"   Ações disponíveis: {num_actions}")

    print("\n⚙️  Preparando sessão TensorFlow...")
    model = None
    obs = None
    model_out = None
    try:
        model, obs, model_out = load_session(model_file, sensor, log_device_placement=False)
    except Exception as exc:
        print(f"   ❌ Falha ao carregar o modelo: {exc}")
        return

    try:
        # Encontrar todos os vídeos
        video_files = sorted(glob.glob(os.path.join(VIDEO_INPUT_DIR, '*.mp4')))

        if not video_files:
            print(f"\n⚠️  Nenhum vídeo encontrado em {VIDEO_INPUT_DIR}")
            return

        print(f"\n📹 Encontrados {len(video_files)} vídeo(s) para processar:")
        for vf in video_files:
            print(f"   - {os.path.basename(vf)}")

        # Processar cada vídeo
        for video_path in video_files:
            video_name = Path(video_path).stem
            output_path = os.path.join(VIDEO_OUTPUT_DIR, f"{video_name}_gradcam.mp4")

            try:
                process_video(
                    video_path,
                    model,
                    obs,
                    model_out,
                    sensor,
                    num_actions,
                    output_path
                )
            except Exception as e:
                print(f"   ❌ Erro ao processar {os.path.basename(video_path)}: {e}")
                import traceback
                traceback.print_exc()
                continue

        print("\n" + "=" * 80)
        print("✅ PROCESSAMENTO CONCLUÍDO!")
        print("=" * 80)
        print(f"\nVídeos processados salvos em: {VIDEO_OUTPUT_DIR}")
    finally:
        if model is not None:
            model.close()
        tf.reset_default_graph()
        _GRADCAM_CACHE.clear()


if __name__ == '__main__':
    main()
