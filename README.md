# Panorama
Stitches overlapping photos into a seamless panorama using SIFT or Harris corner detector. A Streamlit app walks through every step of the pipeline and shows the result and a visualization at each stage.


# Example run
Panorama made from `boat1.jpg`–`boat6.jpg` from the [OpenCV test data](https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching) (full-resolution download, 10703×3738 px):
<img width="10703" height="3738" alt="panorama" src="https://github.com/user-attachments/assets/cbd72b11-9a45-48bf-96e1-3d9082acfb15" />



## Install

### With uv

```
uv sync
```

### With pip

```
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

## Run

With uv:

```
uv run streamlit run app.py
```

With pip:

```
streamlit run app.py
```

## Docker

An image for amd64 and arm64 is built from `main` and published to GitHub Container Registry.

Run it locally and open http://localhost:8501:

```
docker run --rm -p 8501:8501 ghcr.io/bapracz/panorama:latest
```

To build it yourself instead:

```
docker build -t panorama .
docker run --rm -p 8501:8501 panorama
```

### Server

`docker-compose.yml` publishes the app on port 8501 on all interfaces. A reverse proxy or a Cloudflare Tunnel container with `network_mode: host` can reach it at `http://localhost:8501`.

```
docker compose pull
docker compose up -d
```

