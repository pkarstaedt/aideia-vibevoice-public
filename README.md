# VibeVoice TTS Server

This repository contains a Flask-based web server that provides a Text-to-Speech (TTS) API using the `microsoft/VibeVoice-Realtime-0.5B` model by default. It's a component of Aideia, an upcoming proactive personal AI assitant currently in development (https://aideia.ai)

## Features

*   **High-Quality TTS:** Generates speech from text usinga local Microsoft's VibeVoice model.
*   **Multiple Voices:** Supports a variety of speaker voices and languages.
*   **API Interface:** Simple JSON-based API for TTS generation.
*   **Secure:** API access is protected by an API key.
*   **Hardware Acceleration:** Supports running on CUDA and MPS for faster inference.
*   **Easy to Deploy:** A simple Flask application that can be run directly.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd aideia-vibevoice
    ```

2.  **Install Dependencies:**
    The core Python dependencies beyond the ones installed for VibeVoice are listed in `requirements.txt`.
    ```bash
    pip install -r requirements.txt
    ```

3.  **Clone the VibeVoice repo and model:**
    ```bash
    git clone https://github.com/microsoft/VibeVoice
    ```
    Install VibeVoice python module (like pip install .). Careful, as it might not install CUDA-enabled pytorch. For that, uninstall pytorch (uv pip uninstall torch) and reinstall with uv pip install torch --torch-backend=cu129 (for cuda 12.9 in my case, see https://pytorch.org/get-started/locally/ for non-uv installs). Remember to install the same cuda driver versions.  
    Also grab the model files from https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B or https://huggingface.co/microsoft/VibeVoice-1.5B The voice files (`.pt` files) are expected to be in the `voices/streaming_model` directory. They're in the demo directory of the VibeVoice repo.

4.  **Create API Key:**
    Create a file named `api.key` in the root of the project and place your desired API key in it.
    ```bash
    echo "your-secret-api-key" > api.key
    ```

## Running the Server

To start the server, run the `app.py` script:

```bash
python app.py
```

The server will start on `0.0.0.0:5000` by default. Customize host and port.

## API Usage

### /tts

*   **Method:** `POST`
*   **Description:** Generates speech from text.
*   **Headers:**
    *   `x-api-key`: Your secret API key.
*   **Body (JSON):**
    ```json
    {
        "text": "Hello world, this is a test.",
        "speaker": "Emma"
    }
    ```
    The `speaker` parameter is optional. If not provided, a default voice will be used.

*   **Success Response (200):**
    ```json
    {
        "mp3_url": "http://127.0.0.1:5000/generated/xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx.mp3"
    }
    ```

*   **Error Response (401):**
    If the API key is missing or invalid.

### /generated/<filename>

*   **Method:** `GET`
*   **Description:** Downloads the generated audio file.

## Available Voices

The following voices are available for EN from the VibeVoice repository. Use them as the `speaker` value in your API requests.

*   Carter
*   Mike
*   Davis
*   Frank
*   Emma
*   Grace

## License and Notes
This is a very early version of the server, so better don't use it in production envs.