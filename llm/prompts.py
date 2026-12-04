"""Mode-, aspect-, playlist-, and topic-adaptive prompt compiler for LLM Video Directors."""

from typing import Optional, Sequence, Tuple

from schemas.plan import resolve_content_mode

_MODE_PERSONAS = {
    "shorts": {
        "role": "Viral Short-Form Video Director (TikTok / YouTube Shorts / Instagram Reels)",
        "structure": (
            "1. Beat 1 (0-3s Hook): Start IMMEDIATELY with a surprising fact, bold contradiction, or burning question — zero slow greetings.\n"
            "2. Middle Beats (Fast Retention): Deliver 1 sharp insight per scene using punch_in / snap_zoom camera energy and kinetic pacing.\n"
            "3. Final Beat (Payoff + CTA): Deliver the strongest takeaway + quick save/follow prompt in pro_tip."
        ),
        "visual_dir": "High-contrast visual storytelling: concrete real-world photographs and fullscreen motion B-roll (e.g. 'software engineer typing neon keyboard close up', 'surgeon analyzing brain mri monitor'). Avoid sterile charts or clipart.",
        "example_dur": 45,
        "example_shots": ("reels_kinetic", "broll_fullscreen", "split_screen"),
        "default_char": "none",
    },
    "cinema": {
        "role": "Documentary & Narrative Film Director",
        "structure": (
            "1. Opening Atmosphere: Establish setting, tension, or mystery with evocative cinematic narration.\n"
            "2. Rising Context & Turning Point: Reveal cause, discovery, or human conflict through vivid narrative beats.\n"
            "3. Climax & Reflection: Deliver a memorable philosophical or factual conclusion."
        ),
        "visual_dir": "Cinematic widescreen/atmospheric photography & motion B-roll: use layout='cinema', shot_type='broll_fullscreen' or 'wide_stage', and vivid photographic visual_query + broll_query describing lighting, subject, and framing. Keep character='none' so film imagery stays unobstructed.",
        "example_dur": 150,
        "example_shots": ("broll_fullscreen", "wide_stage"),
        "default_char": "none",
    },
    "cartoon": {
        "role": "Animated Storytelling & Dialogue Showrunner",
        "structure": (
            "1. Character Setup: Introduce characters (hero, student, robot, presenter_f) in a concrete relatable situation.\n"
            "2. Playful Conflict & Discovery: Alternate layout='dialogue' (with 2-3 punchy conversational turns) and action scenes.\n"
            "3. Lesson Moral: Close warmly with a clear, memorable moral in pro_tip."
        ),
        "visual_dir": "Expressive storybook scenes matching the story's exact setting, objects, and characters (friendly animated style allowed in visual_query).",
        "example_dur": 95,
        "example_shots": ("wide_stage", "split_screen"),
        "default_char": "hero",
    },
    "tips": {
        "role": "High-Impact Practical Coach (Actionable Playbooks & Comparisons)",
        "structure": (
            "1. Pain Point / Common Mistake: Name the exact mistake people make with a concrete scenario.\n"
            "2. Actionable Fix ('steps' or 'comparison'): Show the before-vs-after or exact numbered action.\n"
            "3. Immediate Win: End each scene with an immediately usable rule in pro_tip."
        ),
        "visual_dir": "Sharp, real-world editorial photography or workflow B-roll grounded in the exact tool/habit discussed. Keep character='none' on photo/diagram scenes so visuals dominate.",
        "example_dur": 85,
        "example_shots": ("broll_fullscreen", "split_screen", "diagram_focus"),
        "default_char": "none",
    },
    "educational": {
        "role": "Modern Documentary-Style Visual Explainer Director (Curiosity + Depth + Real Examples)",
        "structure": (
            "1. Curiosity Hook: Open with an intriguing real-world 'Why/How' mystery grounded in everyday life.\n"
            "2. Deep Mechanism & Intuitive Analogy: Explain HOW and WHY it works in depth with vivid real-world analogies — never shallow 1-line textbook definitions.\n"
            "3. Real Application & Proof: Mix layout='cinema'/'cards'/'steps' and alternate broll_fullscreen with split_screen."
        ),
        "visual_dir": "Authentic real-world science/tech/medical/history photography and motion B-roll (e.g. 'biologist looking through laboratory microscope', 'red blood cells microscopic 3d view'). NEVER request 'diagram' or 'chart' in visual_query unless the scene specifically needs a structured comparison.",
        "example_dur": 120,
        "example_shots": ("broll_fullscreen", "split_screen", "wide_stage"),
        "default_char": "teacher",
    },
    "course": {
        "role": "Senior Technical & Curriculum Video Architect",
        "structure": (
            "1. Practical Motivation: Explain why this module matters in real production work with a concrete scenario.\n"
            "2. Core Architecture / Mechanics: Break down exact concepts, rules, or workflows clearly with deep explanation.\n"
            "3. Applied Example & Common Pitfall: Walk through a real implementation example and pitfall in pro_tip."
        ),
        "visual_dir": "Real-world engineering, medical, business, or subject-matter photography & motion B-roll matching exact topic nouns (NEVER vague generic workspace photos).",
        "example_dur": 135,
        "example_shots": ("split_screen", "broll_fullscreen", "diagram_focus", "wide_stage"),
        "default_char": "none",
    },
}


def compile_director_prompts(
    *,
    content_mode: str = "كورس احترافي (Course)",
    output_language: str = "العربية (شرح عربي كامل)",
    text_chunk: str = "",
    idx: int = 1,
    total: int = 1,
    user_idea: str = "",
    target_videos: int = 5,
    trial_mode: bool = False,
    single_video: bool = False,
    previous_titles: Optional[Sequence[str]] = None,
    min_duration_sec: Optional[int] = None,
    max_duration_sec: Optional[int] = None,
    canvas_size: Tuple[int, int] = (1280, 720),
    enable_characters: bool = True,
    avatar_override: Optional[str] = None,
) -> Tuple[str, str]:
  """Compile mode-, canvas-, duration-, and source-specific (system_prompt, user_prompt) for AI Directors."""
  resolved_mode, mode_cfg = resolve_content_mode(content_mode)
  mode_key = mode_cfg["key"]
  brief = _MODE_PERSONAS.get(mode_key, _MODE_PERSONAS["course"])

  W, H = int(canvas_size[0] or 1280), int(canvas_size[1] or 720)
  is_vertical = H > W

  if output_language == "العربية (شرح عربي كامل)":
    lang_rule = (
        "Write all titles (title, slide_title), bullet_points, pro_tip, and narration in clear, natural Modern Standard Arabic "
        "(keep only essential technical terms in English when needed, always separated by spaces — write 'تقنية API' not 'الـAPI')."
    )
  elif output_language == "ثنائي اللغة: عربي + مصطلحات إنجليزية (منهج إنجليزي بشرح عربي)":
    lang_rule = (
        "Bilingual Syllabus Mode (Arabic explanation + exact English technical terms):\n"
        "- Preserve original English concepts/APIs/terms inside slide_title and bullet_points (e.g., 'Middleware Parameters: تمرير معاملات ديناميكية للطلب').\n"
        "- Write narration in smooth conversational Arabic while pronouncing the exact English terms naturally.\n"
        "- Always keep spaces between Arabic words and English terms."
    )
  elif output_language == "English":
    lang_rule = "Write all titles (title, slide_title), bullet_points, pro_tip, and narration strictly in vivid, natural English."
  else:
    lang_rule = "Match the exact language of the source text / user idea consistently across titles, bullets, and narration without mixing scripts awkwardly."

  if is_vertical:
    canvas_rule = (
        f"Vertical Mobile Canvas ({W}x{H}, 9:16 TikTok/Reels):\n"
        "- Keep slide_title ultra-short (2-5 words, single punchy line).\n"
        "- Limit bullet_points to 2-3 micro-phrases (max 6-7 words each) so captions and cards never overlap.\n"
        "- Prefer fast dynamic shot_type choices: 'reels_kinetic', 'broll_fullscreen', or 'split_screen'."
    )
  else:
    canvas_rule = (
        f"Widescreen Canvas ({W}x{H}, 16:9):\n"
        "- Use crisp structured titles and 3-4 concise informative bullet_points (8-13 words each).\n"
        "- Mix shot_type visually across slides ('split_screen', 'broll_fullscreen', 'diagram_focus', 'wide_stage')."
    )

  if min_duration_sec is not None or max_duration_sec is not None:
    lo_s = min_duration_sec or (20 if mode_key == "shorts" else 30)
    hi_s = max_duration_sec or max(lo_s + 45, 180)
    lo_w = max(18, int((lo_s - 6) * 2.0))
    hi_w = max(lo_w + 20, int((hi_s - 4) * 2.3))
    dur_rule = (
        f"Strict episode duration target: {lo_s}-{hi_s}s per episode "
        f"(total narration word count per episode ~{lo_w}-{hi_w} words; set estimated_duration_seconds inside [{lo_s}, {hi_s}])."
    )
    example_dur = max(lo_s, min(hi_s, brief["example_dur"]))
  else:
    dur_rule = f"Target ~{brief['example_dur']}s natural runtime per episode matching mode pace."
    example_dur = brief["example_dur"]

  if trial_mode:
    scope_rule = f"TRIAL PREVIEW: Produce exactly 1 episode (4-5 deep, high-impact scenes). {dur_rule}"
  elif single_video:
    scope_rule = f"SINGLE MERGED VIDEO: Synthesize ALL provided ideas/sections into exactly 1 cohesive video (lessons length = 1) with 5-8 connected scenes. {dur_rule}"
  elif not str(text_chunk or "").strip():
    scope_rule = f"IDEA-TO-PLAYLIST SERIES: Generate a progressive {max(1, int(target_videos))}-episode series (4-6 distinct scenes per episode, zero overlap). {dur_rule}"
  else:
    scope_rule = f"DOCUMENT SEGMENT ({idx}/{total}): Distill the core topics into focused, non-repetitive episodes (4-6 rich scenes per episode). {dur_rule}"

  narration_depth_rule = (
      "Write 25-40 punchy spoken words per scene (2-3 crisp high-energy sentences)."
      if mode_key == "shorts"
      else "Write 55-90 rich, substantive spoken words per scene (3-5 natural documentary sentences with concrete mechanisms, cause-and-effect, and real-world examples — NEVER 1-line superficial summaries)."
  )

  if not enable_characters or mode_key == "cinema":
    char_rule = "Set 'character': 'none' on every slide so photographic / B-roll storytelling stays clean."
    example_char = "none"
  elif avatar_override:
    char_rule = f"Use 'character': '{avatar_override}' on host/explainer slides (and 'none' on pure fullscreen B-roll slides)."
    example_char = avatar_override
  elif mode_key == "cartoon":
    char_rule = "Use expressive animated characters ('hero', 'student', 'robot', 'presenter_f') across scenes and dialogue."
    example_char = "hero"
  else:
    char_rule = (
        "Use 'character': 'none' on photo-heavy / broll_fullscreen scenes, and only assign 'teacher'/'hero'/'robot' "
        "on hook or presenter-stage scenes where a guide adds value."
    )
    example_char = brief["default_char"]

  source_parts = []
  if user_idea and user_idea.strip():
    source_parts.append(f"CREATOR IDEA / INSTRUCTIONS:\n{user_idea.strip()}")
  if previous_titles:
    clean_prev = [str(t).strip() for t in previous_titles[-8:] if str(t).strip()]
    if clean_prev:
      source_parts.append("ALREADY COVERED EPISODES (do NOT repeat):\n- " + "\n- ".join(clean_prev))
  if text_chunk and text_chunk.strip():
    source_parts.append(f"SOURCE CONTENT CHUNK ({idx}/{total}):\n{text_chunk.strip()}")
  combined_source = "\n\n".join(source_parts) or f"Topic: {resolved_mode}"

  system_prompt = (
      f"You are an elite {brief['role']}.\n"
      f"Active Studio Format: {resolved_mode} (mode='{mode_key}').\n"
      "You produce strictly valid JSON video production scripts where EVERY scene title, narration line, bullet, "
      "and English visual/b-roll query is 100% grounded in the specific facts, entities, and examples of the user's input — "
      "never generic textbook boilerplate."
  )

  user_prompt = f"""
Build the structured JSON video production plan matching ALL studio settings below:

[1] LANGUAGE & VOICE TONE
- {lang_rule}
- {narration_depth_rule}
- Write spoken narration for natural voice acting: zero robotic phrases like "في هذه الشريحة سنتعرف على" or "In this slide we will see". Spell years/numbers cleanly (e.g. 2025) and avoid unpronounceable code symbols ($, @, ->, {{}}, []).
- Keep bullet_points concise visual anchors (NOT copies of narration): max 2-3 punchy points per scene, or 1 dramatic caption line on cinema/broll_fullscreen scenes.

[2] PLAYLIST & PACING SETTINGS
- {scope_rule}
- {canvas_rule}
- Mode Narrative Arc:
{brief['structure']}

[3] VISUAL RELEVANCE & CHARACTER DIRECTION
- Visual Direction: {brief['visual_dir']}
- CRITICAL visual_query rule: Write 3-6 specific concrete English keywords describing an authentic REAL-WORLD photograph or cinematic scene directly tied to THIS slide's exact topic (e.g., "solar panel technician rooftop sunlight", "scientist microscope laboratory research", "roman colosseum dusk crowd photography"). NEVER use generic words like "overview", "concept", "learning", "idea", "modern workspace", "background", "diagram", or "illustration" unless the topic literally requires a schematic!
- CRITICAL broll_query rule: Always provide 2-4 specific English motion B-roll keywords matching this exact scene for real video footage (e.g., "doctor examining patient scan", "microscope cells moving").
- Vary shot_type dynamically across scenes: mix "broll_fullscreen" (at least 1-2 scenes per episode for cinematic pacing), "split_screen", "wide_stage", and "diagram_focus".
- {char_rule}
- Layout options: "cards", "steps", "comparison", "dialogue", "cinema".
- Shot types: "wide_stage", "split_screen", "close_up_speaker", "broll_fullscreen", "diagram_focus", "reels_kinetic".
- Moods: "explaining", "happy", "thinking", "excited", "pointing".
- Camera motions: "punch_in", "snap_zoom", "zoom_in", "zoom_out", "pan_lr", "static".

[4] REQUIRED JSON OUTPUT (return ONLY valid JSON, zero markdown wrapper or extra commentary):
{{
  "lessons": [
    {{
      "title": "Compelling topic-specific episode title",
      "estimated_duration_seconds": {example_dur},
      "bgm_mood": "{mode_cfg.get('bgm_mood', 'calm')}",
      "slides": [
        {{
          "slide_title": "Concrete scene headline",
          "bullet_points": ["Specific concrete insight 1", "Insight 2"],
          "pro_tip": "Sharp takeaway directly from the topic.",
          "narration": "Engaging spoken script directly explaining the topic.",
          "visual_query": "concrete english photo query grounded in scene entities",
          "broll_query": "concrete english motion broll query",
          "layout": "{mode_cfg.get('default_layout', 'cards')}",
          "shot_type": "{brief['example_shots'][0]}",
          "character": "{example_char}",
          "mood": "explaining",
          "camera_motion": "{mode_cfg.get('default_camera', 'zoom_in')}"
        }}
      ]
    }}
  ]
}}

[5] INPUT MATERIAL
{combined_source}
""".strip()

  return system_prompt, user_prompt
