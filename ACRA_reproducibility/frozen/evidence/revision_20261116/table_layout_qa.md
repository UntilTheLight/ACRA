# Final tables IV–V layout and portable replay check

Root inspected the final page_10.png, page_05.png and complete contact sheet after final compilation. These checks supersede the earlier 12-row layout trial.

- Both full-width tables fit without overlapping text or cropped columns. Numeric cells are centered and table text remains footnote size (8 pt), without scaling.
- Table IV separates calibration stimulus, decoder preparation and query processing, preserving all measured values.
- Table V now has six dataset/budget rows and two parallel regime groups, covering all 12 statistical combinations. Both retain channel/full accuracy and signed difference with CI; only source-selected comparisons have Holm-18 p-values. No fixed-regime significance test is implied.
- The final PDF has 11 pages; main text and acknowledgment end on page 10. Title, figures, primary accuracy tables and references retain their prior contents.
- Package-relative source/verify_update_space.py was run against the final compact table. It replays all 18 saved source-selected contrasts and Holm correction, all six fixed paired-t contrasts, and all 12 printed combinations. No fitting, selection or new training occurs.

Final PDF SHA256: 0e5c7e79caed9d8d072b3dd14f7a9bf217063562e95fc5b50cf4afe91920db8d
