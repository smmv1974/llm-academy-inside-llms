# LLM Academy — Inside the Code: Lessons 05–10

This bundle contains six lesson folders, each ready to copy into the existing `deep-dives/` directory. It DOES NOT overwrite Lessons 01–03 or the existing repository README.

Each lesson contains: original source, annotated reference solution, incomplete student exercise, reference tests, student checks, and lesson notes. All reference programs and unit tests passed when this ZIP was created.

## Install to Windows Git clone

Extract this ZIP into `L:\YouTube\LLM\Programs\llm-academy-inside-llms` (make sure `deep-dives` merges with your existing folder).

Run from the repository root:

```powershell
git status
python -m pip install torch
python -m unittest discover -s deep-dives/05-positional-encodings/tests -p 'test_05.py' -v
git add deep-dives/05-positional-encodings/ deep-dives/06-position-and-head-designs/ deep-dives/07-decoder-block/ deep-dives/08-transformer-families/ deep-dives/09-language-model-output-and-decoding/ deep-dives/10-tiny-language-model-training/
git commit -m "Add code walkthrough lessons 05-10"
git push origin main
```

These commands run on your own computer, not inside ChatGPT.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
