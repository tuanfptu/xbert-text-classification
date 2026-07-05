# X-BERT Text Classification Demo

Vietnamese text-classification project with preprocessing dictionaries, X-BERT training notebooks, prediction utilities, and a Streamlit interface.

## Setup

```bash
conda create -n xbert-demo python=3.8
conda activate xbert-demo
pip install -r requirements.txt
```

Download the trained [model artifacts](https://drive.google.com/drive/folders/1wpyemrocUGnbsPS0NyTgDEU25chQay29?usp=drive_link) into `models/`, then run:

```bash
set YOUTUBE_API_KEY=your_youtube_data_api_key
streamlit run main.py
```

The repository excludes trained checkpoints, logs, IDE metadata, and caches. The two notebooks document the training experiments; the `demo/` package contains normalization dictionaries and inference helpers.

Never commit the YouTube Data API key. On macOS/Linux, use `export YOUTUBE_API_KEY=...` instead.
