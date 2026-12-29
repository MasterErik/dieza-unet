# Google Colab Notebooks (`dieza-unet-v7+`)

Планируемый набор ноутбуков для GPU-обучения на Colab (`T4` / `L4` / `A100`):
1. `01_prepare_pdmx_shards.ipynb` — фильтрация `PDMX.csv` (`no_license_conflict`, `all_valid`, `rated_deduplicated`), XML-инъекция кириллицы/церковнославянского и упаковка WebDataset `.tar`-шардов на Google Drive.
2. `02_train_dieza_unet_v7.ipynb` — обучение с копированием шардов в `/content/data`, чекпоинтингом по `mIoU_rare` + `CER`, визуализацией на отложенных сканах каждые 5 эпох.
3. `03_export_and_verify_onnx.ipynb` — RepVGG-фьюзинг, экспорт `ONNX opset 17` (`vision` + `text`) и проверка паритета `PyTorch vs onnxruntime < 1e-4`.
