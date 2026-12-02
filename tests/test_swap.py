import unittest

from swap import gates, recipe, windows
from swap.prompt import build_head_prompt, build_prompt
from swap import pod_client
from swap.pod_client import startup_script


class WindowPlanTest(unittest.TestCase):
    def test_grid(self):
        self.assertEqual([windows.grid_up(n) for n in (1, 5, 6, 22, 23, 107, 124)], [5, 5, 22, 22, 39, 107, 124])

    def test_long_shot_splits_with_overlap_and_short_tail_is_padded(self):
        plan = windows.plan([(0, 243)], [True])
        self.assertEqual([(w.start, w.end, w.length) for w in plan], [(0, 124, 124), (119, 243, 124)])
        plan = windows.plan([(0, 130)], [True])      # the tail window starts earlier instead of rendering 11 frames
        self.assertEqual([(w.start, w.end, w.length, w.padding) for w in plan], [(0, 124, 124, 0), (6, 130, 124, 0)])
        plan = windows.plan([(0, 60)], [True])       # a short shot is one padded window
        self.assertEqual([(w.start, w.end, w.length, w.padding) for w in plan], [(0, 60, 73, 13)])
        for w in plan:
            self.assertLessEqual(w.length, recipe.MAX_WINDOW)
            self.assertEqual(w.length % 17, 5)

    def test_shots_without_the_subject_pass_through_and_windows_never_cross_cuts(self):
        plan = windows.plan([(0, 50), (50, 80), (80, 200)], [True, False, True])
        self.assertIsInstance(plan[1], windows.Passthrough)
        self.assertTrue(all(w.start >= 80 for w in plan[2:]))
        with self.assertRaises(ValueError):
            windows.plan([(0, 50), (60, 80)], [True, True])


class RecipeTest(unittest.TestCase):
    def prompt(self, n=1, speech=True):
        return build_prompt(description='man with a beard', n_identity_refs=n, new_speech=speech, blurred_mouth=True)

    def test_work_size_keeps_aspect_on_the_32_grid(self):
        self.assertEqual(recipe.work_size(1080, 1920), (704, 1280))   # 720 is off the grid: H3 crashed on 720x1280
        self.assertEqual(recipe.work_size(1920, 1080), (1280, 704))
        w, h = recipe.work_size(1000, 1000)
        self.assertEqual((w % 32, h % 32), (0, 0))

    def test_samples_from_an_empty_latent_with_the_guide_anchored(self):
        g = recipe.build_graph(prompt=self.prompt(3), refs=['a.png', 'b.png', 'c.png'], guide='g.mp4', speech='s.wav',
                               width=704, height=1280, length=107, seed=1)
        self.assertEqual(g['14']['inputs']['latent_image'], ['33', 0])     # not the reference node's latent
        self.assertEqual(g['20']['inputs']['latent'], ['33', 0])
        self.assertEqual(g['20']['inputs']['image'], ['3', 0])
        self.assertEqual(g['20']['inputs']['audio'], ['19', 0])            # new speech drives the mouth
        self.assertEqual(g['9']['inputs']['ref_images.ref_image_2'], ['42', 0])
        self.assertEqual(g['13']['inputs']['steps'], recipe.STEPS)

    def test_without_speech_the_original_audio_is_kept(self):
        g = recipe.build_graph(prompt=self.prompt(speech=False), refs=['a.png'], guide='g.mp4', speech=None,
                               width=704, height=1280, length=22, seed=1)
        self.assertEqual(g['17']['inputs']['audio'], ['3', 1])
        self.assertNotIn('19', g)

    def test_invalid_inputs_are_refused_before_any_gpu_work(self):
        ok = dict(prompt=self.prompt(), refs=['a.png'], guide='g.mp4', speech='s.wav', width=704, height=1280, length=107, seed=1)
        for bad in ({'length': 100}, {'width': 720}, {'refs': []}, {'prompt': 'no tags'}):
            with self.assertRaises(ValueError):
                recipe.build_graph(**{**ok, **bad})

    def test_realism_profile_swaps_model_and_chains_add_ons_before_the_swap(self):
        g = recipe.build_graph(prompt=self.prompt(), refs=['a.png'], guide='g.mp4', speech='s.wav', width=704, height=1280,
                               length=107, seed=1, profile='realism')
        self.assertEqual(g['6']['inputs']['unet_name'], recipe.SINGULARITY_UNET)
        chain, node = [], g['31']['inputs']['model']
        while node[0] != '6':
            chain.append(g[node[0]]['inputs']['lora_name']); node = g[node[0]]['inputs']['model']
        self.assertEqual(chain[::-1], [recipe.EMA_LORA, recipe.PEOPLE_LORA])
        base = recipe.build_graph(prompt=self.prompt(), refs=['a.png'], guide='g.mp4', speech='s.wav', width=704, height=1280,
                                  length=107, seed=1)
        self.assertEqual(base['31']['inputs']['model'], ['30', 0])
        self.assertEqual(base['30']['inputs']['lora_name'], recipe.TURBO_LORA)
        self.assertEqual(set(recipe.profile_assets('realism')), {recipe.SINGULARITY_UNET, recipe.EMA_LORA, recipe.PEOPLE_LORA})
        self.assertEqual(recipe.profile_assets('base'), {})
        self.assertIn('summary: r34l1sm,', build_prompt(description='x', n_identity_refs=1, trigger='r34l1sm'))

    def test_pod_startup_pins_comfyui_and_loras(self):
        s = startup_script()
        self.assertIn(recipe.COMFYUI_COMMIT, s)
        for url in recipe.LORA_URLS.values():
            self.assertIn(url, s)


class PromptTest(unittest.TestCase):
    def test_tags_and_cleanup_marks(self):
        p = build_prompt(description='woman in her 30s', n_identity_refs=3, continuity_ref=True, new_speech=True,
                         erased_overlays=True, blurred_mouth=True, blurred_skin=True)
        for tag in ('<Picture 1>', '<Picture 2>', '<Picture 3>', '<Picture 4>', '<Audio 1>'):
            self.assertIn(tag, p)
        self.assertIn('no tattoos', p)
        self.assertIn('never reproduce them', p)
        self.assertNotIn('<Audio 1>', build_prompt(description='x', n_identity_refs=1))


class GatesTest(unittest.TestCase):
    def test_passes_a_clean_swap(self):
        th = gates.thresholds_for(0.70)
        s = gates.WindowScore([0.6] * 20, [0.05] * 20, sample_step=2)
        self.assertTrue(gates.judge_window(s, th), s.reasons)

    def test_catches_snapping_back_to_the_original(self):
        th = gates.thresholds_for(0.70)
        t = [0.6] * 3 + [0.1] * 8 + [0.6] * 9
        o = [0.05] * 3 + [0.7] * 8 + [0.05] * 9
        s = gates.WindowScore(t, o, sample_step=2)
        self.assertEqual(s.longest_snapback(), 16)
        self.assertFalse(gates.judge_window(s, th))
        self.assertTrue(any('snapped back' in r for r in s.reasons))

    def test_catches_the_reference_scene_leaking_in(self):
        th = gates.thresholds_for(0.70)
        s = gates.WindowScore([0.7] * 20, [0.05] * 20, sample_step=2, background=[80.0] * 8 + [12.0] * 12)
        self.assertEqual(s.longest_scene_change(), 16)
        self.assertFalse(gates.judge_window(s, th))
        self.assertTrue(any('background replaced' in r for r in s.reasons))
        ok = gates.WindowScore([0.7] * 20, [0.05] * 20, sample_step=2, background=[15.0] * 20)
        self.assertTrue(gates.judge_window(ok, th), ok.reasons)

    def test_catches_weak_likeness_and_missing_faces(self):
        th = gates.thresholds_for(0.70)
        s = gates.WindowScore([0.2] * 10 + [None] * 10, [0.05] * 10 + [None] * 10)
        self.assertFalse(gates.judge_window(s, th))
        self.assertEqual(len(s.reasons), 2)

    def test_likeness_bar_scales_with_the_identity_and_has_a_floor(self):
        self.assertAlmostEqual(gates.thresholds_for(0.75).likeness, 0.45)
        self.assertEqual(gates.thresholds_for(0.40).likeness, gates.MIN_LIKENESS)

    def test_ladder_tries_a_new_seed_before_a_stronger_swap(self):
        self.assertEqual(gates.LADDER[0].swap_strength, 1.0)
        self.assertNotEqual(gates.LADDER[1].seed_offset, gates.LADDER[0].seed_offset)
        self.assertGreater(gates.LADDER[-1].swap_strength, 1.0)
        self.assertEqual(gates.judge_lipsync(4.0, gates.thresholds_for(0.7)), ['lip sync 4.0 < 5.0'])
        self.assertGreater(gates.NATURAL_LIPSYNC, gates.MIN_LIPSYNC)   # skip the extra mouth pass only near real-footage sync



class HeadModeTest(unittest.TestCase):
    def test_head_mode_swaps_the_add_on_and_scheduler_only(self):
        kw = dict(prompt='<Picture 1> <Audio 1>', refs=['a.png'], guide='g.mp4', speech='s.wav', width=704, height=1280,
                  length=124, seed=1)
        body, head = recipe.build_graph(**kw), recipe.build_graph(**kw, mode='head')
        self.assertEqual(body['31']['inputs']['lora_name'], recipe.SWAP_LORA)
        self.assertEqual(head['31']['inputs']['lora_name'], recipe.HEAD_SWAP_LORA)
        self.assertEqual(head['13']['inputs']['scheduler'], 'beta')
        self.assertEqual(body['13']['inputs']['scheduler'], 'simple')
        self.assertEqual(head['20']['inputs']['image'], ['3', 0])          # the whole guide goes through Add Guide
        self.assertEqual({k: v for k, v in head.items() if k not in ('31', '13')},
                         {k: v for k, v in body.items() if k not in ('31', '13')})
        with self.assertRaises(ValueError):
            recipe.build_graph(**kw, mode='torso')

    def test_head_mode_fetches_its_add_on_and_keeps_the_body_unblurred(self):
        self.assertIn(recipe.HEAD_SWAP_LORA, recipe.profile_assets('base', 'head'))
        self.assertNotIn(recipe.HEAD_SWAP_LORA, recipe.profile_assets('base', 'body'))
        self.assertIn('5a2770de', recipe.profile_assets('base', 'head')[recipe.HEAD_SWAP_LORA][0])
        self.assertEqual(recipe.MODES['head']['max_refs'], 1)
        self.assertFalse(recipe.MODES['head']['blur_skin'])

    def test_head_prompt_follows_the_published_template(self):
        p = build_head_prompt(description='Male, short dark-brown hair, full beard', new_speech=True,
                              erased_overlays=True, blurred_mouth=True)
        self.assertTrue(p.startswith('head_swap:'))
        for part in ('<Picture 1>', '<Video 1>', '<Subject 2>', '<Audio 1>', 'Facial details of <Subject 1>:\nMale, short',
                     'retention_analysis:', 'smudged patches', 'blurred lower face'):
            self.assertIn(part, p)
        self.assertNotIn('<Picture 2>', p)
        self.assertIn('<Picture 2>', build_head_prompt(description='x', continuity_ref=True))
        self.assertNotIn('<Audio 1>', build_head_prompt(description='x'))
        self.assertIn('r34l1sm, [video editing', build_head_prompt(description='x', trigger='r34l1sm'))
        d = build_head_prompt(description='man with a neatly trimmed beard, fair skin, and wearing a black crew-neck t-shirt')
        self.assertIn('trimmed beard, fair skin\n', d)
        self.assertNotIn('t-shirt', d)



class PodPlacementTest(unittest.TestCase):
    def test_a_pod_placed_in_a_stuck_datacenter_is_replaced(self):
        calls, killed = [], []
        placements = iter([{'id': 'a', 'costPerHr': 2.69, 'machine': {'location': 'RO'}},
                           {'id': 'b', 'costPerHr': 2.69, 'machine': {'location': 'IE'}}])
        def fake_gql(q, v=None):
            calls.append(q)
            if 'gpuTypes' in q:
                return {'gpuTypes': [{'securePrice': 2.69}]}
            return {'podFindAndDeployOnDemand': next(placements)}
        import tempfile, unittest.mock as um
        with tempfile.TemporaryDirectory() as d, um.patch.object(pod_client, 'gql', fake_gql), \
                um.patch.object(pod_client, 'terminate', killed.append), \
                um.patch.object(pod_client, 'startup_script', lambda: 'true'), \
                um.patch.object(pod_client.subprocess, 'Popen'), \
                um.patch.object(pod_client.pathlib.Path, 'read_text', lambda self: 'ssh-ed25519 AAAA test'):
            rec = pod_client.Pod(d).create('t', 5.0)
        self.assertEqual(killed, ['a'])
        self.assertEqual(rec['id'], 'b')

    def test_a_pod_refused_for_its_price_is_terminated(self):
        killed = []
        import tempfile, unittest.mock as um
        with tempfile.TemporaryDirectory() as d, \
                um.patch.object(pod_client, 'gql', lambda q, v=None: {'gpuTypes': [{'securePrice': None}]} if 'gpuTypes' in q
                                else {'podFindAndDeployOnDemand': {'id': 'x', 'costPerHr': 2.69, 'machine': {'location': 'US'}}}), \
                um.patch.object(pod_client, 'terminate', killed.append), \
                um.patch.object(pod_client, 'startup_script', lambda: 'true'), \
                um.patch.object(pod_client.pathlib.Path, 'read_text', lambda self: 'ssh-ed25519 AAAA test'):
            with self.assertRaises(RuntimeError):
                pod_client.Pod(d).create('t', 0.5)
        self.assertEqual(killed, ['x'])

    def test_gpus_priced_over_the_budget_are_never_deployed(self):
        deployed = []
        def fake_gql(q, v=None):
            if 'gpuTypes' in q:
                return {'gpuTypes': [{'securePrice': 8.99 if v['id'] == 'NVIDIA B200' else 2.69}]}
            deployed.append(v['input']['gpuTypeId'])
            raise RuntimeError('There are no longer any instances available')
        import tempfile, unittest.mock as um
        with tempfile.TemporaryDirectory() as d, um.patch.object(pod_client, 'gql', fake_gql), \
                um.patch.object(pod_client, 'startup_script', lambda: 'true'), \
                um.patch.object(pod_client.pathlib.Path, 'read_text', lambda self: 'ssh-ed25519 AAAA test'):
            with self.assertRaises(RuntimeError) as e:
                pod_client.Pod(d).create('t', 1.0)
        self.assertNotIn('NVIDIA B200', deployed)
        self.assertIn('no Blackwell GPU available', str(e.exception))   # so the bench waits for a GPU it can afford

    def test_a_big_budget_still_never_buys_the_expensive_gpu(self):
        deployed = []
        def fake_gql(q, v=None):
            if 'gpuTypes' in q:
                return {'gpuTypes': [{'securePrice': 8.99 if v['id'] == 'NVIDIA B200' else 2.69}]}
            deployed.append(v['input']['gpuTypeId'])
            raise RuntimeError('There are no longer any instances available')
        import tempfile, unittest.mock as um
        with tempfile.TemporaryDirectory() as d, um.patch.object(pod_client, 'gql', fake_gql), \
                um.patch.object(pod_client, 'startup_script', lambda: 'true'), \
                um.patch.object(pod_client.pathlib.Path, 'read_text', lambda self: 'ssh-ed25519 AAAA test'):
            with self.assertRaises(RuntimeError) as e:
                pod_client.Pod(d).create('t', 2.5)
        self.assertNotIn('NVIDIA B200', deployed)
        self.assertIn('no Blackwell GPU available', str(e.exception))   # waits for a normal GPU instead




class RestyleModeTest(unittest.TestCase):
    def test_restyle_uses_the_first_frame_propagate_recipe(self):
        kw = dict(prompt='vfx_edit: x <Picture 1>', refs=['look.png'], guide='g.mp4', speech=None, width=704,
                  height=1280, length=124, seed=1)
        g = recipe.build_graph(**kw, mode='restyle')                 # full quality: no speed add-on, no sigma shift
        self.assertEqual(g['31']['inputs']['lora_name'], recipe.FFP_LORA)
        self.assertEqual(g['31']['inputs']['model'], ['6', 0])
        self.assertNotIn('30', g); self.assertNotIn('32', g)
        self.assertEqual(g['10']['inputs']['model'], ['31', 0]); self.assertEqual(g['13']['inputs']['model'], ['31', 0])
        self.assertEqual((g['12']['inputs']['sampler_name'], g['13']['inputs']['scheduler'], g['13']['inputs']['steps']),
                         ('res_multistep', 'simple', 20))
        self.assertEqual(g['20']['inputs']['audio'], ['3', 1])                    # the person's own audio stays
        self.assertEqual(set(recipe.profile_assets('base', 'restyle')), {recipe.FFP_LORA})
        fast = recipe.build_graph(**kw, mode='restyle-fast')         # the add-on author's fast settings
        self.assertEqual(fast['30']['inputs']['lora_name'], recipe.TAOMATE_LORA)
        self.assertEqual((fast['12']['inputs']['sampler_name'], fast['13']['inputs']['steps']), ('dpmpp_sde_gpu', 6))
        self.assertIn(recipe.TAOMATE_LORA, recipe.profile_assets('base', 'restyle-fast'))

    def test_official_restyle_feeds_the_clip_as_a_video_reference(self):
        g = recipe.build_graph(prompt='subject_definitions: <Video 1> <Audio 1>', refs=['keyart.png', 'room.png'],
                               guide='g.mp4', speech=None, width=704, height=1280, length=124, seed=1, mode='restyle-ref')
        self.assertNotIn('20', g); self.assertNotIn('33', g); self.assertNotIn('31', g); self.assertNotIn('32', g)
        self.assertEqual(g['9']['inputs']['ref_videos.ref_video_0'], ['3', 0])
        self.assertEqual(g['9']['inputs']['ref_video_audios.ref_video_audio_0'], ['3', 1])
        self.assertEqual(g['9']['inputs']['ref_images.ref_image_1'], ['41', 0])
        self.assertEqual(g['10']['class_type'], 'BasicGuider'); self.assertEqual(g['10']['inputs']['model'], ['6', 0])
        self.assertEqual(g['14']['inputs']['latent_image'], ['9', 1])
        self.assertEqual((g['12']['inputs']['sampler_name'], g['13']['inputs']['steps']), ('res_multistep', 20))
        fast = recipe.build_graph(prompt='x', refs=['k.png'], guide='g.mp4', speech=None, width=704, height=1280,
                                  length=124, seed=1, mode='restyle-ref-fast')
        self.assertEqual(fast['30']['inputs']['lora_name'], recipe.OFFICIAL_TURBO_LORA)
        self.assertEqual((fast['10']['inputs']['model'], fast['13']['inputs']['steps']), (['30', 0], 4))
        self.assertEqual(recipe.profile_assets('base', 'restyle-ref'), {})

    def test_vfx_prompt_keeps_the_performance(self):
        from swap.restyle import vfx_prompt
        p = vfx_prompt('a bright apartment')
        self.assertTrue(p.startswith('vfx_edit: a bright apartment'))
        for part in ('hand gestures', 'mouth movements', '<Picture 1>'):
            self.assertIn(part, p)



class MediaTest(unittest.TestCase):
    def test_portrait_phone_clip_with_rotation_tag(self):
        from swap.media import parse_size
        self.assertEqual(parse_size({'streams': [{'width': 3840, 'height': 2160, 'side_data_list': [{'rotation': -90}]}]}), (2160, 3840))
        self.assertEqual(parse_size({'streams': [{'width': 1920, 'height': 1080, 'tags': {'rotate': '90'}}]}), (1080, 1920))
        self.assertEqual(parse_size({'streams': [{'width': 1080, 'height': 1920}]}), (1080, 1920))
        self.assertEqual(parse_size({'streams': [{'width': 1920, 'height': 1080, 'side_data_list': [{'rotation': 180}]}]}), (1920, 1080))


class RunPodApiTest(unittest.TestCase):
    def test_reads_retry_a_dropped_connection_but_pod_creation_does_not(self):
        import http.client, io, json as js, unittest.mock as um
        calls = []
        def flaky(req, timeout=60):
            calls.append(js.loads(req.data)['query'])
            if len(calls) == 1:
                raise http.client.RemoteDisconnected('Remote end closed connection without response')
            return io.BytesIO(js.dumps({'data': {'ok': True}}).encode())
        with um.patch.object(pod_client.urllib.request, 'urlopen', flaky), um.patch.object(pod_client, '_key', lambda: 'k'), \
                um.patch.object(pod_client.time, 'sleep', lambda s: None):
            self.assertEqual(pod_client.gql('query { pod { id } }'), {'ok': True})
            self.assertEqual(len(calls), 2)
            calls.clear()
            with self.assertRaises(http.client.RemoteDisconnected):
                pod_client.gql('mutation { podFindAndDeployOnDemand { id } }')
            self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
