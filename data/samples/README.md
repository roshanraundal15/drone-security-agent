# Real footage (not committed)

Put short drone clips here (`.mp4`, `.avi`, `.mov`). They are git-ignored.

Free sources:
- **Okutama-Action** - aerial videos of people doing actions (walking, standing, carrying, running). Good for loitering/people tests.
- **VisDrone** - drone video of vehicles and pedestrians.
- **Pexels / Pixabay** - search "drone parking lot", "aerial gate", "drone night security" (free licence).

Keep clips short (30-120 s); the free Gemini tier is rate-limited. Then:

```bash
python -m drone_agent video --video data/samples/your_clip.mp4 --provider gemini --zone main_gate \
    --start-time 2026-11-24T23:55:00 --max-frames 40
```

Captions are cached in `data/captions_cache.json` - commit that file so the run can be replayed without an API key.
