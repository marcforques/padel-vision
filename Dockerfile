# Imagen de Padel Vision: la app (Streamlit) y el análisis de vídeos (CLI).
# Multi-stage: en la primera etapa se instalan las dependencias con uv y en la segunda
# solo se copia el entorno ya instalado. La imagen final no lleva uv ni cachés.

ARG PYTHON_VERSION=3.11
ARG UV_VERSION=0.13.3

# --- Etapa 1: instalar dependencias ---------------------------------------------
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Primero solo las dependencias: esta capa se reutiliza mientras no cambie uv.lock
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# Después el código del paquete
COPY src ./src
RUN uv sync --locked --no-dev

# --- Etapa 2: imagen final --------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim

# Librerías del sistema: OpenCV (libgl1, libglib2.0) y ffmpeg para trabajar con vídeo
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Usuario sin privilegios: el contenedor no se ejecuta como root
RUN useradd --create-home --uid 1000 padel
WORKDIR /app

# El entorno y el código pertenecen a root (solo lectura para el usuario padel).
# Solo la carpeta /app es del usuario, para que pueda descargar los pesos del modelo.
COPY --from=builder /app /app
COPY app ./app
COPY scripts ./scripts
COPY db ./db
COPY .streamlit ./.streamlit
RUN chown padel:padel /app

ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER padel

# Los datos (vídeos, base de datos Gold) no van en la imagen: se montan en /app/data
VOLUME ["/app/data"]
EXPOSE 8501

# Docker comprueba cada 30 s que la app responde
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]