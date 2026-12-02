"""The one pinned MiniMax H3 character-swap recipe. Every run uses these exact versions so results
are comparable across benchmark runs; change them only together with a benchmark rerun."""
from __future__ import annotations

FPS = 24
MAX_WINDOW = 124          # frames per H3 job; at 243 frames the swap held for only ~30 frames
OVERLAP = 5               # frames shared by neighbouring windows, crossfaded on assembly

COMFYUI_COMMIT = '77a66bf383752e8de414fded865bbe72d27e7e7f'      # ComfyUI 0.46; 0.34 lacks the guide semantics
BASE_IMAGE = ('ghcr.io/bhumanai/minimax-h3-runpod-worker@sha256:'
              'fd93d7ce7ecd06d95d1e158673f7d8e8f89e5d6aa139e7ab26eb43733acf5a2a')
LATENTSYNC_COMMIT = 'a229c3948406bc2cf6eaf4873e662e70c6a04746'
LATENTSYNC_WEIGHTS = ('ByteDance/LatentSync-1.6', 'c42c7e6c8e9c213626389fa7d9a3c444b8536353')
RVM_COMMIT = '53d74c6826735f01f4406b5ca9075eee27bec094'
EASYOCR_VERSION = '1.7.2'

UNET = 'minimax_h3_ref2va_pruned_int8_convrot.safetensors'
TEXT_ENCODER = 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'
VIDEO_VAE = 'minimax_h3_video_vae_fp16.safetensors'
AUDIO_VAE = 'minimax_h3_audio_vae_fp32.safetensors'
SWAP_LORA = 'minimax_h3_character_swap_v1.1_ref2va_fro.safetensors'
TURBO_LORA = 'minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors'
LORA_URLS = {
    SWAP_LORA: 'https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/'
               '5a2770de134c2f006790dddcb9ecaad3d88836f2/loras/' + SWAP_LORA,
    TURBO_LORA: 'https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI/resolve/'
                'bb2bc497cbaca89dadd0bcf1856eed4f8275be20/experimental/' + TURBO_LORA,
}
STEPS = 8                 # the turbo add-on is an 8-step model; 20 plain steps lost the swap on fast turns
SIGMA_SHIFT = (12.0, 3.0)

# Skin-realism recipe (from the "Minimax H3, most realistic skin" workflow): a skin-tuned H3 fine-tune, the
# turbo v4 step600 EMA speed add-on and fal's Realism People add-on (trigger r34l1sm), all run on our own pods.
SINGULARITY_UNET = 'Minimax-h3_Singularity_ref2va_v2_pruned_int8_convrot_r2.safetensors'
EMA_LORA = 'minimax_h3_turbo_v4_step600_ema_comfyui.safetensors'
PEOPLE_LORA = 'h3-realism-people-t2v-i2v-r2v.safetensors'
PROFILE_ASSETS = {   # name -> (pinned url, ComfyUI model folder); fetched on the pod only when a case uses the profile
    SINGULARITY_UNET: ('https://huggingface.co/WAS/Minimax-h3_Singularity_v2_pruned/resolve/'
                       '2c54612f80170dcaa780229eabd2b6126c462b72/' + SINGULARITY_UNET, 'diffusion_models'),
    EMA_LORA: ('https://huggingface.co/t8star/minimax_h3_turbo_v4_step600_ema_DasiwaREF2VAHybridV1_0_curveproj1025_compat_v001/'
               'resolve/fad61152f4a42a02494114f4094ca82d68ca04f5/' + EMA_LORA, 'loras'),
    PEOPLE_LORA: ('https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA/resolve/'
                  '039cc8579d7aa357a882d7f4111b25da4f72dccc/' + PEOPLE_LORA, 'loras'),
}
PROFILES = {
    'base': {'unet': UNET, 'loras': [(TURBO_LORA, 1.0)], 'trigger': ''},
    'realism': {'unet': SINGULARITY_UNET, 'loras': [(EMA_LORA, 1.0), (PEOPLE_LORA, 1.0)], 'trigger': 'r34l1sm'},
}

# What gets replaced. 'body': the whole person (character swap add-on). 'head': only the head, keeping the
# performer's body, clothing, light and room (experimental head swap add-on, same author). The head swap
# takes one face picture, per its docs, and its published workflow uses the beta scheduler.
HEAD_SWAP_LORA = 'minimax_h3_head_swap_v1.0_r32.safetensors'
PROFILE_ASSETS[HEAD_SWAP_LORA] = ('https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/'
                                  '5a2770de134c2f006790dddcb9ecaad3d88836f2/loras/' + HEAD_SWAP_LORA, 'loras')
# 'restyle': keep the person's whole real performance (face, hands, timing, voice) and change only the setting, light
# or outfit. An image model edits the first frame (the blueprint); the first-frame-propagate VFX Edit add-on carries
# that look through the clip. Settings are the ones that worked for the food swaps (2026-11-30).
FFP_LORA = 'minimax_h3_vfx_edit_v1.0_r128_ffp.safetensors'
OFFICIAL_TURBO_LORA = 'minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors'   # in the worker image already
TAOMATE_LORA = 'minimax_h3_taomate_3step_lora_avg_rank_19_bf16.safetensors'
PROFILE_ASSETS[FFP_LORA] = ('https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/'
                            '5a2770de134c2f006790dddcb9ecaad3d88836f2/loras/' + FFP_LORA, 'loras')
PROFILE_ASSETS[TAOMATE_LORA] = ('https://huggingface.co/Kijai/MiniMax-H3_comfy/resolve/'
                                'fbf3495813247e00cd86570d4238da68dbd8f93e/loras/' + TAOMATE_LORA, 'loras')
MODES = {
    'body': {'lora': SWAP_LORA, 'scheduler': 'simple', 'max_refs': None, 'blur_skin': True},
    'head': {'lora': HEAD_SWAP_LORA, 'scheduler': 'beta', 'max_refs': 1, 'blur_skin': False},
    # Full quality (the worker's own no-speed-add-on settings). The 3-step speed add-on doubled facial contrast and
    # blew highlights versus the soft blueprint (run 13, 2026-12-02); Don: "remove the speed addon".
    'restyle': {'lora': FFP_LORA, 'scheduler': 'simple', 'sampler': 'res_multistep', 'steps': 20,
                'turbo': [], 'sigma_shift': False, 'max_refs': 1, 'blur_skin': False},
    # The add-on author's fast VFX Edit settings, kept for comparison.
    'restyle-fast': {'lora': FFP_LORA, 'scheduler': 'sgm_uniform', 'sampler': 'dpmpp_sde_gpu', 'steps': 6,
                     'turbo': [(TAOMATE_LORA, 1.0)], 'max_refs': 1, 'blur_skin': False},
    # The official ComfyUI "MiniMax H3 Video Restyling" workflow: no add-ons; the person's clip goes in as a native
    # video reference with its audio (not Add Guide), key art and location pictures set the look, the sampler starts
    # from the reference node's latent, BasicGuider, res_multistep/simple/20. The prompt follows its six-section format.
    'restyle-ref': {'lora': None, 'scheduler': 'simple', 'sampler': 'res_multistep', 'steps': 20, 'turbo': [],
                    'sigma_shift': False, 'video_ref': True, 'max_refs': 3, 'blur_skin': False},
    # Same with the official lightx2v ref2v 4-step speed add-on (ships in the worker image).
    'restyle-ref-fast': {'lora': None, 'scheduler': 'simple', 'sampler': 'res_multistep', 'steps': 4,
                         'turbo': [(OFFICIAL_TURBO_LORA, 1.0)], 'sigma_shift': False, 'video_ref': True, 'max_refs': 3,
                         'blur_skin': False},
}


def profile_assets(profile: str, mode: str = 'body') -> dict:
    p = PROFILES[profile]
    loras = MODES[mode]['turbo'] if 'turbo' in MODES[mode] else p['loras']
    names = [p['unet']] + [n for n, _ in loras] + ([MODES[mode]['lora']] if MODES[mode]['lora'] else [])
    return {n: PROFILE_ASSETS[n] for n in names if n in PROFILE_ASSETS}


def work_size(src_w: int, src_h: int, long_edge: int = 1280) -> tuple[int, int]:
    """Render size: source aspect, long edge 1280, both sides multiples of 32 (H3 patch grid)."""
    if src_w <= 0 or src_h <= 0:
        raise ValueError('source size must be positive')
    scale = long_edge / max(src_w, src_h)
    w, h = round(src_w * scale / 32) * 32, round(src_h * scale / 32) * 32
    return max(32, w), max(32, h)


def build_graph(*, prompt: str, refs: list[str], guide: str, speech: str | None, width: int, height: int,
                length: int, seed: int, swap_strength: float = 1.0, prefix: str = 'swap/out', profile: str = 'base',
                mode: str = 'body') -> dict:
    """ComfyUI API graph. The guide clip is anchored with Add Guide on an empty AV latent (sampling
    from the reference node's latent made H3 copy the guide), refs become <Picture 1..n>, and new
    speech becomes <Audio 1> so the mouth is drawn from it."""
    if not refs:
        raise ValueError('at least one reference image is required')
    if width % 32 or height % 32:
        raise ValueError('width and height must be multiples of 32')
    if length < 5 or length % 17 != 5:
        raise ValueError('length must be 17k + 5 frames')
    video_ref = bool(MODES.get(mode, {}).get('video_ref'))
    for k in range(1, len(refs) + 1):        # the official restyle prompt cites the look pictures without tags
        if not video_ref and f'<Picture {k}>' not in prompt:
            raise ValueError(f'prompt must name <Picture {k}>')
    if speech and '<Audio 1>' not in prompt:
        raise ValueError('prompt must name <Audio 1> when new speech is given')
    if profile not in PROFILES:
        raise ValueError(f'unknown profile {profile}')
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode}')
    prof, md = PROFILES[profile], MODES[mode]
    g: dict[str, dict] = {
        '2': {'class_type': 'LoadVideo', 'inputs': {'file': guide}},
        '3': {'class_type': 'GetVideoComponents', 'inputs': {'video': ['2', 0]}},
        '4': {'class_type': 'VAELoader', 'inputs': {'vae_name': VIDEO_VAE}},
        '5': {'class_type': 'VAELoader', 'inputs': {'vae_name': AUDIO_VAE}},
        '6': {'class_type': 'UNETLoader', 'inputs': {'unet_name': prof['unet'], 'weight_dtype': 'default'}},
        '7': {'class_type': 'CLIPLoader', 'inputs': {'clip_name': TEXT_ENCODER, 'type': 'minimax', 'device': 'default'}},
        '31': {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': None, 'lora_name': md['lora'], 'strength_model': float(swap_strength)}},
        '32': {'class_type': 'MiniMaxH3SigmaShift', 'inputs': {'model': ['31', 0], 'shift_video': SIGMA_SHIFT[0], 'shift_audio': SIGMA_SHIFT[1]}},
        '9': {'class_type': 'MiniMaxH3ReferenceToVideo', 'inputs': {
            'clip': ['7', 0], 'vae': ['4', 0], 'audio_vae': ['5', 0], 'prompt': prompt,
            'width': width, 'height': height, 'length': length, 'ref_image_size': 'match'}},
        '33': {'class_type': 'EmptyMiniMaxH3LatentAV', 'inputs': {'width': width, 'height': height, 'length': length}},
        '20': {'class_type': 'MiniMaxH3AddGuide', 'inputs': {
            'positive': ['9', 0], 'latent': ['33', 0], 'vae': ['4', 0], 'audio_vae': ['5', 0],
            'image': ['3', 0], 'frame_idx': 0}},
        '10': {'class_type': 'CFGGuider', 'inputs': {'model': ['32', 0], 'positive': ['20', 0], 'negative': ['20', 0], 'cfg': 1.0}},
        '11': {'class_type': 'RandomNoise', 'inputs': {'noise_seed': int(seed)}},
        '12': {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': md.get('sampler', 'euler')}},
        '13': {'class_type': 'BasicScheduler', 'inputs': {'model': ['32', 0], 'scheduler': md['scheduler'], 'steps': md.get('steps', STEPS), 'denoise': 1.0}},
        '14': {'class_type': 'SamplerCustomAdvanced', 'inputs': {
            'noise': ['11', 0], 'guider': ['10', 0], 'sampler': ['12', 0], 'sigmas': ['13', 0], 'latent_image': ['33', 0]}},
        '15': {'class_type': 'VAEDecode', 'inputs': {'samples': ['14', 0], 'vae': ['4', 0]}},
        '17': {'class_type': 'CreateVideo', 'inputs': {'images': ['15', 0], 'fps': float(FPS), 'bit_depth': 8, 'color_space': 'sRGB'}},
        '18': {'class_type': 'SaveVideo', 'inputs': {'video': ['17', 0], 'filename_prefix': prefix, 'format': 'auto'}},
    }
    prev = ['6', 0]                        # profile add-ons first, then the swap add-on
    for k, (name, strength) in enumerate(md['turbo'] if 'turbo' in md else prof['loras']):
        nid = str(30 + k) if k == 0 else str(34 + k)
        g[nid] = {'class_type': 'LoraLoaderModelOnly', 'inputs': {'model': prev, 'lora_name': name, 'strength_model': float(strength)}}
        prev = [nid, 0]
    if md['lora']:
        g['31']['inputs']['model'] = prev; top = ['31', 0]
    else:
        del g['31']; top = prev
    if md.get('sigma_shift', True) is False:
        del g['32']
    else:
        g['32']['inputs']['model'] = top; top = ['32', 0]
    g['10']['inputs']['model'] = top; g['13']['inputs']['model'] = top
    if video_ref:                          # official restyle: the clip is a reference, not a frame-aligned guide
        del g['20'], g['33']
        g['9']['inputs']['ref_videos.ref_video_0'] = ['3', 0]
        g['9']['inputs']['ref_video_audios.ref_video_audio_0'] = ['3', 1]
        g['10'] = {'class_type': 'BasicGuider', 'inputs': {'model': top, 'conditioning': ['9', 0]}}
        g['14']['inputs']['latent_image'] = ['9', 1]
        g['17']['inputs']['audio'] = ['3', 1]
        for k, name in enumerate(refs):
            g[str(40 + k)] = {'class_type': 'LoadImage', 'inputs': {'image': name}}
            g['9']['inputs'][f'ref_images.ref_image_{k}'] = [str(40 + k), 0]
        return g
    for k, name in enumerate(refs):
        nid = str(40 + k)
        g[nid] = {'class_type': 'LoadImage', 'inputs': {'image': name}}
        g['9']['inputs'][f'ref_images.ref_image_{k}'] = [nid, 0]
    if speech:
        g['19'] = {'class_type': 'LoadAudio', 'inputs': {'audio': speech}}
        g['9']['inputs']['ref_audios.ref_audio_0'] = ['19', 0]
        g['20']['inputs']['audio'] = ['19', 0]
        g['17']['inputs']['audio'] = ['19', 0]
    else:
        g['20']['inputs']['audio'] = ['3', 1]
        g['17']['inputs']['audio'] = ['3', 1]
    return g
