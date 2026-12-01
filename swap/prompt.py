"""Swap prompt from an identity description and what the cleanup step changed in the guide.
The same template serves every video; only facts measured from the source and the identity pack vary."""
from __future__ import annotations

import re


def picture_tags(n: int) -> str:
    tags = [f'<Picture {k}>' for k in range(1, n + 1)]
    return tags[0] if n == 1 else ', '.join(tags[:-1]) + ' and ' + tags[-1]


def build_prompt(*, description: str, n_identity_refs: int, continuity_ref: bool = False,
                 new_speech: bool = False, erased_overlays: bool = False, blurred_mouth: bool = False,
                 blurred_skin: bool = False, trigger: str = '') -> str:
    """description: who the target is, e.g. 'man in his late 20s with short wavy dark-brown hair, ...'.
    Identity refs come first (<Picture 1..n>); an optional continuity ref (the previous window's swapped
    frame) is the last picture."""
    if not description.strip():
        raise ValueError('identity description is required')
    if n_identity_refs < 1:
        raise ValueError('at least one identity reference is required')
    ids = picture_tags(n_identity_refs)
    same = ' (the same person from different angles)' if n_identity_refs > 1 else ''
    cont = ''
    if continuity_ref:
        cont = (f' <Picture {n_identity_refs + 1}> is the previous moment of this same swapped video: keep '
                f'<Subject 1> looking exactly as there.')
    marks = []
    if erased_overlays:
        marks.append('smudged patches where on-screen text or graphics were removed: draw the clean background or clothing there')
    if blurred_mouth:
        marks.append('a blurred lower face: draw <Subject 1>\'s own real mouth, lips, teeth and jaw there'
                     + (' moving to <Audio 1>' if new_speech else ''))
    if blurred_skin:
        marks.append('blurred bare skin: draw <Subject 1>\'s own skin, arms and hands there, with no tattoos or markings '
                     'unless <Subject 1> has them')
    cleanup = ''
    if marks:
        cleanup = (' The guide has cleanup marks that are not part of the scene, never reproduce them: '
                   + '; '.join(marks) + '.')
    speech = ''
    if new_speech:
        speech = (' <Audio 1> is <Subject 1>\'s new speech: lips, jaw and mouth shapes follow the exact words and '
                  'timing of <Audio 1>, not the guide subject\'s mouth.')
    return (
        f'body_swap: subject_definitions: <Subject 1> is the {description.strip()} shown in {ids}{same}, whose '
        f'identity, face, head, hair, skin, body shape, proportions and clothing define the character in the target '
        f'video.{cont} The guide video provides the scene and the performance: its background, environment, lighting, '
        f'camera, framing, body pose, hand and arm movement, head rotation, gaze direction and facial expression, '
        f'frame by frame; only the main subject of the guide video is replaced: their face, hair, skin, markings, '
        f'body and clothing become <Subject 1>.{speech}{cleanup}\n'
        f'summary: {trigger + ", " if trigger else ""}[video generation + reference] Replace the guide subject with <Subject 1>, keeping the scene, camera '
        f'and the complete motion of the guide video{", while they say <Audio 1>" if new_speech else ""}.\n'
        f'detailed_description: [Shot 1] <Subject 1> takes the exact place of the guide subject and moves with the same '
        f'timing, body pose, gestures, head motion and gaze, while keeping the exact likeness from {ids}: the same eye '
        f'shape, nose, jawline, facial hair, hairline, skin, body shape and clothing in every frame, with no trace of '
        f'the original person. Real skin texture with pores and small imperfections, natural camera sharpness and '
        f'noise, no smoothing or beauty filter. The background, lighting, colors and camera movement of the guide '
        f'video are preserved. Prevent identity drift, clothing changes, texture crawling and flicker.'
    )


def build_head_prompt(*, description: str, continuity_ref: bool = False, new_speech: bool = False,
                      erased_overlays: bool = False, blurred_mouth: bool = False, trigger: str = '') -> str:
    """Head-only swap, in the head swap add-on's published structure: <Picture 1> is the one face picture,
    the guide (<Video 1>) keeps the body, clothing, motion, light and room. New speech and cleanup marks
    are added the same way as the body swap prompt."""
    if not description.strip():
        raise ValueError('identity description is required')
    description = re.split(r',?\s*(?:and\s+)?(?:is\s+)?wearing\b', description)[0]   # the head only: clothing stays the performer's
    cont = ''
    if continuity_ref:
        cont = (' <Picture 2> is the previous moment of this same edited video: keep <Subject 1>\'s head looking '
                'exactly as there.')
    marks = []
    if erased_overlays:
        marks.append('smudged patches where on-screen text or graphics were removed: draw the clean background or clothing there')
    if blurred_mouth:
        marks.append('a blurred lower face: draw <Subject 1>\'s own real mouth, lips, teeth, beard and jaw there'
                     + (' moving to <Audio 1>' if new_speech else ''))
    cleanup = (' The guide has cleanup marks that are not part of the scene, never reproduce them: '
               + '; '.join(marks) + '.') if marks else ''
    speech = (' <Audio 1> is <Subject 1>\'s new speech: lips, jaw and mouth shapes follow the exact words and timing '
              'of <Audio 1>, not the original mouth in <Video 1>.') if new_speech else ''
    say = ', while <Subject 1> says <Audio 1>' if new_speech else ''
    return (
        'head_swap:\n\nsubject_definitions:\n\n'
        '<Subject 1> is the reference head identity from <Picture 1>, including the complete head, facial identity, '
        'facial structure, head shape, hairstyle, hairline, skin appearance, proportions, and all distinctive visual '
        f'features.{cont}\n\nFacial details of <Subject 1>:\n{description.strip()}\n\n'
        '<Subject 2> is the original person in <Video 1>, whose body, neck, clothing, pose, physical proportions below '
        'the head, actions, motion, timing, and interaction with the environment must remain unchanged.\n\n'
        '<Video 1> is the source video for the target video edit, providing the original body performance, motion, '
        'camera movement, framing, timing, lighting, environment, scene composition, and temporal structure.'
        f'{speech}{cleanup}\n\n'
        f'summary:\n\n{trigger + ", " if trigger else ""}[video editing + reference generation]\n\n'
        'The target video is an edited version of <Video 1>. Replace only the entire head of <Subject 2> with the '
        'reference head identity defined by <Subject 1> from <Picture 1>. Preserve the source video\'s body, clothing, '
        f'performance, motion, camera behavior, environment, lighting, timing, and composition{say}.\n\n'
        'retention_analysis:\n\n'
        '<Subject 1> (appears throughout the target video): attribute_transfer - the complete head identity from '
        '<Picture 1>, including facial identity, facial structure, hairstyle, head shape, proportions, skin appearance, '
        'and distinctive features, is transferred consistently onto the body of <Subject 2>.\n\n'
        '<Subject 2> (appears throughout the target video): partially_preserved - the original body, neck position, '
        'clothing, pose, motion, gestures, actions, and physical performance are preserved, while only the original '
        'head is replaced.\n\n'
        '<Video 1> (entire target timeline): partially_preserved - the original video timing, body motion, camera '
        'movement, framing, lighting, background, environment, scene composition, and temporal structure are '
        'preserved; only the subject\'s head appearance is modified.\n\n'
        'detailed_description:\n\n'
        'Preserve <Video 1> as the complete temporal and compositional foundation of the target video. <Subject 2> '
        'retains the exact original body, clothing, pose, body proportions, movement, gestures, actions, speed, timing, '
        'and interaction with the environment.\n\n'
        'Replace only the entire original head of <Subject 2> with <Subject 1>, the reference head identity from '
        '<Picture 1>. Preserve the complete recognizable identity of <Subject 1>, including facial structure, skull and '
        'head shape, hairstyle, hairline, skin appearance, facial proportions, eyes, eyebrows, nose, mouth, jawline, '
        'ears, and distinctive identifying features.\n\n'
        'The transferred head follows the original head motion and performance of <Subject 2> throughout <Video 1>, '
        'including head rotation, tilt, pitch, yaw, natural translation, facial orientation, gaze direction, and '
        'perspective changes. Maintain anatomically correct head scale and a seamless connection between the '
        'transferred head and the original neck.\n\n'
        'Preserve the lighting conditions of <Video 1> on the transferred head. The head naturally responds to changes '
        'in illumination, shadows, highlights, color temperature, exposure, depth of field, motion blur, occlusion, '
        'camera angle, and perspective while continuously maintaining the identity established by <Picture 1>. Real '
        'skin texture with pores and small imperfections, natural camera sharpness and noise, no smoothing.\n\n'
        'Maintain strong temporal consistency across every frame. Prevent identity drift, facial morphing, hairstyle '
        'changes, head-size fluctuations, geometry instability, texture crawling, temporal flickering, frame-to-frame '
        'inconsistency, or sudden changes in facial appearance.\n\n'
        'Do not alter the body, clothing, hands, pose, gestures, action, background, objects, environment, camera '
        'trajectory, framing, lens behavior, scene timing, or composition inherited from <Video 1>. The final result '
        'should appear as though <Subject 1>\'s head naturally belonged to <Subject 2>\'s body during the original '
        'recorded performance.'
    )
