from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import wave

import h5py
import matplotlib.pyplot as plt
from numba import guvectorize, njit
import numpy as np
from numpy.lib.stride_tricks import as_strided
import pandas as pd
import patsy
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.multivariate.manova import MANOVA


# Unit I: OOP WAV I/O, custom exception, and Pandas alignment

class SampleRateMismatchError(Exception):
    def __init__(self, expected_sr: int, actual_sr: int, source: str = "<memory>"):
        self.expected_sr = expected_sr
        self.actual_sr = actual_sr
        self.source = source
        super().__init__(f"{source}: expected {expected_sr} Hz, got {actual_sr} Hz")


@dataclass
class AudioClip:
    clip_id: str
    sample_rate: int
    pcm16: np.ndarray
    samples: np.ndarray


class WavAudioEngine:
    def __init__(self, target_sr: int = 16000):
        self.target_sr = int(target_sr)

    def load_wav(self, filepath: str | Path, verify_sr: bool = True) -> AudioClip:
        path = Path(filepath)
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.getnframes()
            raw = wf.readframes(frames)

        if verify_sr and sr != self.target_sr:
            raise SampleRateMismatchError(self.target_sr, sr, str(path))

        if width == 2:
            pcm = np.frombuffer(raw, dtype="<i2")
        elif width == 1:
            u8 = np.frombuffer(raw, dtype=np.uint8).astype(np.int16)
            pcm = ((u8 - 128) << 8).astype(np.int16)
        else:
            raise ValueError(f"Unsupported WAV width: {width}")

        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)

        norm = np.clip(pcm.astype(np.float32) / 32768.0, -1.0, 1.0)
        return AudioClip(clip_id=path.stem, sample_rate=sr, pcm16=pcm, samples=norm)

    @staticmethod
    def save_wav(filepath: str | Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
        out = Path(filepath)
        out.parent.mkdir(parents=True, exist_ok=True)
        pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm.tobytes())
        return out


def align_metadata(clips: list[AudioClip], speakers: pd.DataFrame, transcripts: pd.DataFrame) -> pd.DataFrame:
    clip_table = pd.DataFrame(
        [
            {
                "clip_id": c.clip_id,
                "speaker_id": c.clip_id.split("_")[0],
                "sample_rate": c.sample_rate,
                "duration_sec": len(c.samples) / float(c.sample_rate),
                "rms_energy": float(np.sqrt(np.mean(c.samples ** 2))),
                "zcr": float(np.mean(np.abs(np.diff(np.signbit(c.samples).astype(np.int8))))),
            }
            for c in clips
        ]
    )

    return (
        clip_table.assign(
            clip_id=lambda d: d["clip_id"].str.strip(),
            speaker_id=lambda d: d["speaker_id"].str.strip(),
        )
        .merge(speakers.assign(speaker_id=lambda d: d["speaker_id"].str.strip()), on="speaker_id", how="inner")
        .merge(transcripts.assign(clip_id=lambda d: d["clip_id"].str.strip()), on="clip_id", how="inner")
        .assign(
            phoneme_count=lambda d: d["phonemes"].str.split().str.len(),
            speaking_rate_pps=lambda d: d["phoneme_count"] / d["duration_sec"].clip(lower=1e-3),
            log_rms=lambda d: np.log1p(d["rms_energy"] * 1000.0),
        )
        .sort_values(["emotion", "clip_id"])
        .reset_index(drop=True)
    )


# Unit II: Patsy interactions, statsmodels MANOVA/OLS, and scikit-learn

def analyze_prosody_and_classify(df: pd.DataFrame) -> dict[str, object]:
    y_dm, x_dm = patsy.dmatrices(
        "pitch_hz + jitter_pct + spectral_centroid_hz ~ C(emotion) * C(speaker_sex) + speaking_rate_pps",
        data=df,
        return_type="dataframe",
    )

    manova = MANOVA.from_formula(
        "pitch_hz + jitter_pct + spectral_centroid_hz ~ C(emotion) * C(speaker_sex) + speaking_rate_pps",
        data=df,
    ).mv_test()

    ols_fits = {
        col_name: sm.OLS.from_formula(
            f"{col_name} ~ C(emotion) * C(speaker_sex) + speaking_rate_pps", data=df
        ).fit()
        for col_name in ["pitch_hz", "jitter_pct", "spectral_centroid_hz"]
    }

    features = ["pitch_hz", "jitter_pct", "spectral_centroid_hz", "speaking_rate_pps", "log_rms", "zcr"]
    X = df[features].to_numpy(dtype=np.float64)
    y = df["emotion"].to_numpy()
    strat = y if pd.Series(y).value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=7, stratify=strat)
    clf = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=120, random_state=7))
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    return {
        "patsy_shapes": (y_dm.shape, x_dm.shape),
        "manova": manova,
        "ols_fits": ols_fits,
        "classifier": clf,
        "accuracy": float(accuracy_score(y_test, preds)),
    }


# Unit III: NumPy repeat/tile, strided frames, and @guvectorize ufuncs

def upsample_and_synthesize(
    signal: np.ndarray,
    factor: int = 2,
    sample_rate: int = 16000,
    f0_hz: float = 190.0,
    harmonics: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(signal, dtype=np.float32)

    stuffed = np.zeros(x.size * factor, dtype=np.float32)
    stuffed[::factor] = x * factor
    fir = np.ones(factor, dtype=np.float32) / factor
    upsampled = np.convolve(stuffed, fir, mode="same").astype(np.float32)

    t = np.arange(upsampled.size, dtype=np.float32) / float(sample_rate)
    h_idx = np.arange(1, harmonics + 1, dtype=np.float32)[:, None]
    weights = np.tile(1.0 / h_idx, (1, 1))
    synth = np.sum(weights * np.sin(2.0 * np.pi * f0_hz * h_idx * t[None, :]), axis=0)
    synth = (synth / (np.max(np.abs(synth)) + 1e-8)).astype(np.float32)

    _ = np.repeat(x[:4], factor)
    return upsampled, synth


def frame_audio_strided(signal: np.ndarray, frame_size: int = 400, hop_size: int = 160) -> np.ndarray:
    x = np.ascontiguousarray(signal, dtype=np.float32)
    if x.size < frame_size:
        x = np.pad(x, (0, frame_size - x.size))
    n_frames = 1 + (x.size - frame_size) // hop_size
    step = x.strides[0]
    return as_strided(x, shape=(n_frames, frame_size), strides=(hop_size * step, step), writeable=False)


@guvectorize(
    ["void(float32[:], float32, float32[:])", "void(float64[:], float64, float64[:])"],
    "(n),()->(n)",
    nopython=True,
    target="cpu",
)
def soft_clip_ufunc(x, drive, out):
    scale = 1.0 / np.tanh(drive) if drive > 1e-6 else 1.0
    for i in range(x.shape[0]):
        out[i] = np.tanh(drive * x[i]) * scale


@guvectorize(
    ["void(float32[:], float32[:, :], float32[:])", "void(float64[:], float64[:, :], float64[:])"],
    "(f),(m,f)->(m)",
    nopython=True,
    target="cpu",
)
def mel_energy_ufunc(power_spec, filterbank, out):
    n_mels = filterbank.shape[0]
    n_bins = power_spec.shape[0]
    for m in range(n_mels):
        total = 0.0
        for k in range(n_bins):
            total += filterbank[m, k] * power_spec[k]
        out[m] = np.log(total + 1e-10)


def create_mel_bank(sample_rate: int, n_fft: int, n_mels: int = 26) -> np.ndarray:
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_pts = np.linspace(hz_to_mel(20.0), hz_to_mel(sample_rate / 2.0), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    bank = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        up = (freqs - left) / max(center - left, 1e-8)
        down = (right - freqs) / max(right - center, 1e-8)
        bank[m - 1] = np.maximum(0.0, np.minimum(up, down))
    return bank


# Unit IV: Structured arrays, @njit autocorrelation, HDF5, and plots

CLIP_RECORD_DTYPE = np.dtype(
    [
        ("clip_id", "S24"),
        ("sample_rate", np.int32),
        ("num_samples", np.int32),
        ("pitch_hz", np.float32),
        ("rms_energy", np.float32),
    ]
)


@njit
def estimate_pitch_njit(frame: np.ndarray, sample_rate: int, f_min: float = 75.0, f_max: float = 500.0) -> float:
    n = frame.shape[0]
    min_lag = max(1, int(sample_rate / f_max))
    max_lag = min(n - 1, int(sample_rate / f_min))
    if max_lag <= min_lag:
        return 0.0

    mean_v = 0.0
    for i in range(n):
        mean_v += frame[i]
    mean_v /= n

    e0 = 0.0
    for i in range(n):
        d = frame[i] - mean_v
        e0 += d * d
    if e0 < 1e-12:
        return 0.0

    best_lag = -1
    best_r = -1.0
    for lag in range(min_lag, max_lag + 1):
        r = 0.0
        for i in range(n - lag):
            r += (frame[i] - mean_v) * (frame[i + lag] - mean_v)
        r /= e0
        if r > best_r:
            best_r = r
            best_lag = lag

    return float(sample_rate) / float(best_lag) if (best_lag > 0 and best_r >= 0.25) else 0.0


def log_mel_spectrogram(
    samples: np.ndarray, sample_rate: int = 16000, n_fft: int = 512, hop: int = 160, n_mels: int = 40
) -> np.ndarray:
    frames = frame_audio_strided(samples, frame_size=n_fft, hop_size=hop)
    win = np.hanning(n_fft).astype(np.float32)
    power = (np.abs(np.fft.rfft(frames * win[None, :], axis=1)) ** 2).astype(np.float32)
    bank = create_mel_bank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    return np.log10(np.maximum(power @ bank.T, 1e-10)).T.astype(np.float32)


def write_hdf5_store(h5_path: str | Path, clips: list[AudioClip], meta_arr: np.ndarray, sample_rate: int = 16000) -> Path:
    out = Path(h5_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as hf:
        hf.attrs["sample_rate"] = sample_rate
        pcm_grp = hf.create_group("raw_pcm")
        mel_grp = hf.create_group("mel_spectrograms")
        for clip in clips:
            pcm_grp.create_dataset(clip.clip_id, data=clip.samples, compression="gzip", compression_opts=4)
            mel_grp.create_dataset(
                clip.clip_id,
                data=log_mel_spectrogram(clip.samples, sample_rate=clip.sample_rate),
                compression="gzip",
                compression_opts=4,
            )
        hf.create_dataset("metadata", data=meta_arr)
    return out


def plot_diagnostics(clip: AudioClip, df: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t = np.arange(clip.samples.size) / float(clip.sample_rate)
    mel = log_mel_spectrogram(clip.samples, sample_rate=clip.sample_rate)

    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    ax[0].plot(t, clip.samples, linewidth=0.8)
    ax[0].set_title(f"Waveform - {clip.clip_id}")
    ax[0].set_xlabel("Time (s)")
    ax[0].set_ylabel("Amplitude")

    img = ax[1].imshow(mel, aspect="auto", origin="lower", cmap="magma")
    ax[1].set_title(f"Log-Mel Spectrogram - {clip.clip_id}")
    ax[1].set_xlabel("Frame")
    ax[1].set_ylabel("Mel Band")
    fig.colorbar(img, ax=ax[1], label="log10 Power")
    fig.tight_layout()
    p1 = out / "waveform_mel.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    sns.violinplot(data=df, x="emotion", y="pitch_hz", inner="box", ax=ax2)
    ax2.set_title("Pitch by Emotion")
    fig2.tight_layout()
    p2 = out / "pitch_violin.png"
    fig2.savefig(p2, dpi=130)
    plt.close(fig2)

    return [p1, p2]


# Unit V: PySpark feature extraction and PyTorch vs. Keras 3 benchmark

def spark_extract(rows: list[dict[str, object]], whl_path: Path | None = None) -> pd.DataFrame:
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql.functions import col, pandas_udf
        from pyspark.sql.types import DoubleType
    except ImportError:
        return pd.DataFrame(
            [{**r, "spark_rms": float(np.sqrt(np.mean(np.asarray(r["audio"], dtype=np.float32) ** 2)))} for r in rows]
        )

    spark = SparkSession.builder.master("local[2]").appName("SpeechEmotionSpark").getOrCreate()
    try:
        if whl_path is not None and whl_path.exists():
            spark.sparkContext.addPyFile(str(whl_path))

        tuples = [
            (
                str(r["clip_id"]),
                str(r["emotion"]),
                str(r["speaker_sex"]),
                int(r["sample_rate"]),
                [float(v) for v in r["audio"]],
                float(r["pitch_hz"]),
                float(r["jitter_pct"]),
                float(r["spectral_centroid_hz"]),
                float(r["speaking_rate_pps"]),
                float(r["log_rms"]),
                float(r["zcr"]),
            )
            for r in rows
        ]
        sdf = spark.createDataFrame(
            tuples,
            schema=[
                "clip_id", "emotion", "speaker_sex", "sample_rate", "audio",
                "pitch_hz", "jitter_pct", "spectral_centroid_hz",
                "speaking_rate_pps", "log_rms", "zcr",
            ],
        )

        @pandas_udf(DoubleType())
        def rms_udf(s: pd.Series) -> pd.Series:
            return s.apply(lambda arr: float(np.sqrt(np.mean(np.square(np.asarray(arr, dtype=np.float32))))))

        return sdf.withColumn("spark_rms", rms_udf(col("audio"))).drop("audio").toPandas()
    finally:
        spark.stop()


def benchmark_dl(df: pd.DataFrame, epochs: int = 15) -> dict[str, object]:
    cols = ["pitch_hz", "jitter_pct", "spectral_centroid_hz", "speaking_rate_pps", "log_rms", "zcr"]
    classes = sorted(df["emotion"].unique())
    mapping = {c: i for i, c in enumerate(classes)}

    X = df[cols].to_numpy(dtype=np.float32)
    y = df["emotion"].map(mapping).to_numpy(dtype=np.int64)
    strat = y if pd.Series(y).value_counts().min() >= 2 else None

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=7, stratify=strat)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    out: dict[str, object] = {}

    try:
        import torch
        import torch.nn as nn

        torch.manual_seed(7)
        model = nn.Sequential(
            nn.Linear(X_tr_s.shape[1], 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, len(classes)),
        )
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        crit = nn.CrossEntropyLoss()

        x_tr_t = torch.from_numpy(X_tr_s)
        y_tr_t = torch.from_numpy(y_tr)
        model.train()
        for _ in range(epochs):
            opt.zero_grad()
            crit(model(x_tr_t), y_tr_t).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(torch.from_numpy(X_te_s)), dim=1).numpy()
        out["pytorch_acc"] = float(accuracy_score(y_te, preds))
    except ImportError:
        out["pytorch_acc"] = "torch not installed"

    try:
        os.environ.setdefault("KERAS_BACKEND", "torch")
        import keras
        from keras import layers

        keras.utils.set_random_seed(7)
        n_feat = X_tr_s.shape[1]
        X_tr_2d = X_tr_s.reshape(-1, 1, n_feat, 1)
        X_te_2d = X_te_s.reshape(-1, 1, n_feat, 1)

        inp = keras.Input(shape=(1, n_feat, 1))
        x = layers.Conv2D(16, (1, 3), padding="same", activation="relu")(inp)
        seq = layers.Reshape((n_feat, 16))(x)
        attn = layers.MultiHeadAttention(num_heads=2, key_dim=8)(seq, seq)
        seq = layers.LayerNormalization()(seq + attn)
        ffn = layers.Dense(16)(layers.Dense(32, activation="swish")(seq))
        seq = layers.LayerNormalization()(seq + ffn)
        pooled = layers.GlobalAveragePooling1D()(seq)
        pred_out = layers.Dense(len(classes), activation="softmax")(pooled)

        k_model = keras.Model(inp, pred_out)
        k_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-2),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        k_model.fit(X_tr_2d, y_tr, epochs=epochs, batch_size=8, verbose=0)
        k_preds = np.argmax(k_model.predict(X_te_2d, verbose=0), axis=1)
        out["keras3_acc"] = float(accuracy_score(y_te, k_preds))
    except ImportError:
        out["keras3_acc"] = "keras not installed"

    return out


def make_sample_data(tmp_dir: Path, sample_rate: int = 16000) -> tuple[list[AudioClip], pd.DataFrame, pd.DataFrame]:
    engine = WavAudioEngine(target_sr=sample_rate)
    rng = np.random.default_rng(7)
    speakers = [("s1", "F", 28), ("s2", "M", 32), ("s3", "F", 37), ("s4", "M", 24)]
    emotions = {
        "neutral": (160.0, 0.4, 1450.0, 0.12, "AH HH L OW"),
        "happy": (235.0, 0.8, 2250.0, 0.22, "IY HH AE P IY"),
        "angry": (265.0, 1.4, 2700.0, 0.30, "AE NG G R IY"),
        "sad": (135.0, 0.9, 1050.0, 0.10, "S AE D"),
    }

    spk_df = pd.DataFrame(speakers, columns=["speaker_id", "speaker_sex", "age"])
    tr_rows = []
    clips: list[AudioClip] = []
    t = np.linspace(0.0, 1.0, sample_rate, endpoint=False, dtype=np.float32)

    for spk_id, sex, _ in speakers:
        for emo, (f0_base, jitter, centroid, amp, phn) in emotions.items():
            for i in range(3):
                clip_id = f"{spk_id}_{emo}_{i:02d}"
                f0 = f0_base * (1.08 if sex == "F" else 0.92) + rng.normal(0.0, 4.0)
                mod = 0.01 * (jitter / 1.5) * np.sin(2.0 * np.pi * 6.0 * t)
                wav_sig = amp * (
                    np.sin(2.0 * np.pi * f0 * (t + mod))
                    + 0.4 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
                    + 0.03 * rng.standard_normal(sample_rate).astype(np.float32)
                )
                p = engine.save_wav(tmp_dir / "wavs" / f"{clip_id}.wav", wav_sig, sample_rate=sample_rate)
                clips.append(engine.load_wav(p, verify_sr=True))
                tr_rows.append(
                    {
                        "clip_id": clip_id,
                        "emotion": emo,
                        "phonemes": phn,
                        "pitch_hz": float(f0),
                        "jitter_pct": float(max(0.05, jitter + rng.normal(0.0, 0.08))),
                        "spectral_centroid_hz": float(centroid + rng.normal(0.0, 85.0)),
                    }
                )

    return clips, spk_df, pd.DataFrame(tr_rows)


def main() -> None:
    sr = 16000
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        clips, speakers, transcripts = make_sample_data(tmp_path, sample_rate=sr)

        try:
            raise SampleRateMismatchError(sr, 22050, "sample_22k.wav")
        except SampleRateMismatchError as err:
            print("[Unit I]", err)

        df = align_metadata(clips, speakers, transcripts)
        stats = analyze_prosody_and_classify(df)
        print("[Unit II] acc:", round(stats["accuracy"], 3))

        _, synth = upsample_and_synthesize(clips[0].samples, factor=2, sample_rate=sr)
        frames = frame_audio_strided(synth, frame_size=400, hop_size=160)
        clipped = soft_clip_ufunc(synth, 2.0)
        bank = create_mel_bank(sample_rate=sr, n_fft=512, n_mels=26)
        pwr = (np.abs(np.fft.rfft(frames[0], n=512)) ** 2).astype(np.float32)
        mel_vec = mel_energy_ufunc(pwr, bank)
        print("[Unit III] frames:", frames.shape, "mel_vec:", mel_vec.shape, "max_clip:", round(float(np.max(np.abs(clipped))), 3))

        meta_rows = []
        for clip, row in zip(clips, df.itertuples(index=False)):
            f0_est = estimate_pitch_njit(clip.samples[:1600], clip.sample_rate)
            meta_rows.append(
                (
                    clip.clip_id.encode("ascii")[:24],
                    clip.sample_rate,
                    clip.samples.size,
                    float(f0_est if f0_est > 0 else row.pitch_hz),
                    float(row.rms_energy),
                )
            )
        meta_arr = np.array(meta_rows, dtype=CLIP_RECORD_DTYPE)
        h5_path = write_hdf5_store(tmp_path / "data.h5", clips, meta_arr, sample_rate=sr)
        plots = plot_diagnostics(clips[1], df, tmp_path / "plots")
        print("[Unit IV] h5:", h5_path.stat().st_size, "plots:", len(plots))

        spark_rows = [
            {
                "clip_id": c.clip_id,
                "emotion": r.emotion,
                "speaker_sex": r.speaker_sex,
                "sample_rate": c.sample_rate,
                "audio": c.samples,
                "pitch_hz": r.pitch_hz,
                "jitter_pct": r.jitter_pct,
                "spectral_centroid_hz": r.spectral_centroid_hz,
                "speaking_rate_pps": r.speaking_rate_pps,
                "log_rms": r.log_rms,
                "zcr": r.zcr,
            }
            for c, r in zip(clips, df.itertuples(index=False))
        ]
        spark_df = spark_extract(spark_rows)
        dl_res = benchmark_dl(df, epochs=15)
        print("[Unit V] spark rows:", len(spark_df), "dl:", dl_res)


if __name__ == "__main__":
    main()