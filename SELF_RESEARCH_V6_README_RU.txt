SELF v6 — ADAPTIVE / HYBRID / RESEARCH BUILD

Основные изменения:
1) ADAPTIVE semantic segmentation по умолчанию.
   - OpenCV предлагает scene-change candidates (HSV histogram + frame difference).
   - отдельный Gemini pass выбирает финальные семантические границы;
   - целевой диапазон 12–25 эпизодов;
   - fallback: uniform 20×5%;
   - segmentation_method/confidence и event_boundaries сохраняются.

2) Hybrid retrieval.
   - dense Gemini embedding + dependency-free BM25;
   - score = alpha*dense + (1-alpha)*sparse, alpha по умолчанию 0.65;
   - /ask возвращает dense_score, sparse_score, final score и matched_fields;
   - SELF Chat также использует hybrid retrieval.

3) Memory Size / EME accounting.
   - memory_tokens (воспроизводимая UTF-8/4 approximation), embedding_bytes,
     image_bytes, memory_bytes_total, memory_units_normalized (KiB-equivalent);
   - GET /experiment/memory-size/{video_id}.

4) Experience Unit.
   - event_boundaries_json;
   - segmentation_confidence;
   - source_evidence = visual/audio/both;
   - temporal_relation_type (сейчас next);
   - более строгий grounding: скрытые мотивы/эмоции/причины не выводятся без evidence.

5) Ablation flags в форме /encode и в UI Research / ablation settings:
   segmentation=uniform|adaptive
   include_image=true|false
   include_structure=true|false
   include_audio=true|false
   retrieval_mode=dense|hybrid

6) Reproducibility.
   - prompt_version, analysis_model, embedding_model, temperature, seed,
     segmentation config и experiment config сохраняются в SQLite;
   - GET /experiment/export отдаёт research-friendly JSON dump.

Важно: uniform 20×5% теперь является baseline/ablation, а не основной логикой SELF.
Новых Python-зависимостей не добавлено.
