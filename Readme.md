# SignSight - Traffic Sign Recognition

SignSight is a computer vision learning project that trains a convolutional neural network (CNN) to classify images into 43 German Traffic Sign Recognition Benchmark (GTSRB) categories. Its Streamlit web app includes Home, Try it, Gallery, Project, and Training pages. Uploaded predictions are saved under `outputs/gallery` on the computer running the app.

The classifier labels an image containing a traffic sign. It does not locate signs in a full road scene.

## Features

- Train the CNN and view training and validation progress.
- Upload a traffic sign image or try an example from the training data.
- View the predicted category, confidence, and other likely matches.
- Browse a local gallery of saved upload predictions.
- Use CUDA when available, with CPU fallback.

## Dataset setup

Download the GTSRB training images, test images, and test ground-truth archive from the [official GTSRB download page](https://benchmark.ini.rub.de/gtsrb_dataset.html). Extract them under `dataset/raw/` so the folders match the paths expected in `src/data_loader.py`:

```text
dataset/raw/
├── GTSRB_Final_Training_Images/
├── GTSRB_Final_Test_Images/
└── GTSRB_Final_Test_GT/
```

Dataset files are intentionally excluded from this repository. They must be downloaded separately.

## Start the web app

Open PowerShell in the project folder and activate the existing virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the project dependencies through Python:

```powershell
python -m pip install -r requirements.txt
```

Start the app from PowerShell:

```powershell
python -m streamlit run .\app\app.py
```

Streamlit opens the website in your browser. If it does not, open the local URL printed in the terminal, usually `http://localhost:8501`.

On Windows, you can also double-click `run_app.bat` in the project folder to start the server and open the app.

## Train, then predict

1. In **Training**, choose the number of epochs, batch size, and learning rate, then select **Start training**.
2. Watch the epoch progress and training/validation loss and accuracy. Training uses CUDA when available and otherwise falls back to CPU.
3. When training and test evaluation finish, the best validation checkpoint is saved to `models/traffic_sign_cnn.pth`.
4. In **Try it**, upload a JPG, PNG, or PPM image and select **Predict this sign**. You can also try a built-in sample. Uploaded predictions are saved in **Gallery**, with the image, category, confidence, and top matches.

The GTSRB files must be extracted under `dataset/raw` as described in the project structure. A previously saved model remains available for predictions while another training run is in progress.

## Command-line training

Training can also be started from PowerShell:

```powershell
python .\src\train.py --epochs 10
```

The checkpoint is saved as `models/traffic_sign_cnn.pth` and used by the web app. Model files and dataset archives are excluded from Git; train locally after cloning to create a checkpoint.

## Project structure

```text
Traffic-Sign-Recognition/
├── app/app.py
├── assets/signsight_mascot.svg
├── dataset/raw/       # Download separately; excluded from Git
├── models/            # Checkpoints; excluded from Git
├── outputs/gallery/   # Local prediction history; excluded from Git
├── src/
│   ├── data_loader.py
│   ├── model.py
│   └── train.py
├── .streamlit/config.toml
├── requirements.txt
└── Readme.md
```
