"""Swap prompt from an identity description and what the cleanup step changed in the guide.
The same template serves every video; only facts measured from the source and the identity pack vary."""
from __future__ import annotations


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
