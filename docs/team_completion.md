# Before submitting (team checklist — not included in the ZIP)

Deadline: **Friday 4 December 2026, 23:59 Astana time (UTC+5)**. One member submits on Moodle.
Everything technical is done and verified; the items below are the ones only the team can do, and they carry
the 5 points for "Recorded presentation and individual contribution" (§8 of the brief).

1. **Full names — done.** Aman Kalbiat, Daniyar Kabirov and Zhassulan Permegali now appear in the report's
   author block, the slides, the README and the notebooks. Check the spelling once more.
2. **Contribution statement — drafted, please check.** The report, slides and video script use an even split:
   Aman (question, data audit, split, baseline), Daniyar (CNN, dropout comparison, training loop, checks),
   Zhassulan (statistics, overfitting/pilot/post-hoc analyses, error analysis). This is a proposal: if any line
   does not match what that person actually did, edit it in `report/report.tex` and in `CONTRIBUTIONS` in
   `scripts/build_slides.py`, then rebuild (step 4).
3. **Review.** The statement says all three members reviewed the full submission, so each of you should actually
   read the report, both notebooks and the slides before submitting.
4. **Rebuild:** `python scripts/build_report_tables.py && python scripts/build_report_figures.py &&
   sh tools/compile_latex.sh report/report.tex output/pdf && python scripts/build_slides.py`.
5. **Record about 15 minutes** (14–15 is ideal) following `output/ROBT407_video_script_v2.docx`:
   - every member speaks and explains their own contribution (fill the highlighted lines in the script);
   - include the short code walkthrough (Daniyar, slide 9: open `src/study.py`, show `SmallCNN`,
     `_train_one`, `freeze`, `evaluate`);
   - cover question, data, split, models, controlled change, results, limitations; the script already does;
   - check that every face/voice is clear and the slides are readable in the recording.
6. **Video access:** upload to Moodle if size permits, otherwise a short PDF with a stable link that opens
   without requesting access (test it in a private browser window); keep it available until grading ends.
7. **Package:** `python scripts/package_submission.py` (it refuses to build while markers remain), then
   unzip it into a new folder and run `python scripts/verify_package.py` there.
8. **Submit:** report PDF, code ZIP, slides PDF, and the recording or its link PDF. Keep the receipt.
