"""
Audio Processing Module
Handles audio loading, STFT analysis, and reconstruction
The key to reversibility is storing BOTH magnitude AND phase information
"""

import numpy as np
import librosa
import soundfile as sf
from scipy import signal
from typing import Tuple, Optional
import os


class AudioProcessor:
    def __init__(self, n_fft: int = 2048, hop_length: int = 512, sr: int = 22050):
        """
        Initialize audio processor
        
        Args:
            n_fft: FFT window size (affects frequency resolution)
            hop_length: Number of samples between frames (affects time resolution)
            sr: Sample rate
        """
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sr = sr
        self.original_sr = None
        
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file and return waveform with sample rate"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        # Load audio and resample to target sr
        y, sr = librosa.load(file_path, sr=self.sr, mono=True)
        self.original_sr = sr
        return y, sr
    
    def audio_to_stft(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert audio to Short-Time Fourier Transform
        Returns magnitude and phase - BOTH needed for perfect reconstruction
        
        Args:
            y: Audio waveform
            
        Returns:
            magnitude: Magnitude spectrum (for visual bars height)
            phase: Phase spectrum (for perfect reconstruction)
        """
        # Compute STFT
        stft = librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length)
        
        # Separate magnitude and phase
        magnitude = np.abs(stft)
        phase = np.angle(stft)
        
        return magnitude, phase
    
    def stft_to_audio(self, magnitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
        """
        Reconstruct audio from magnitude and phase using inverse STFT
        This is the EXACT reconstruction - no information loss
        
        Args:
            magnitude: Magnitude spectrum
            phase: Phase spectrum
            
        Returns:
            y: Reconstructed audio waveform
        """
        # Combine magnitude and phase back into complex STFT
        stft = magnitude * np.exp(1j * phase)
        
        # Inverse STFT
        y = librosa.istft(stft, hop_length=self.hop_length)
        
        return y
    
    def save_audio(self, y: np.ndarray, file_path: str, sr: Optional[int] = None):
        """Save audio to file"""
        sr = sr or self.sr
        sf.write(file_path, y, sr)
    
    def get_mel_spectrogram(self, y: np.ndarray, n_mels: int = 128) -> np.ndarray:
        """Get mel spectrogram for visualization (lossy, for display only)"""
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft, 
            hop_length=self.hop_length, n_mels=n_mels
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def get_frequency_bands(self, magnitude: np.ndarray, n_bands: int = 64) -> np.ndarray:
        """
        Group frequencies into bands for visualization
        Returns averaged magnitude per band per time frame
        """
        n_freq_bins = magnitude.shape[0]
        band_size = n_freq_bins // n_bands
        
        bands = np.zeros((n_bands, magnitude.shape[1]))
        for i in range(n_bands):
            start = i * band_size
            end = min((i + 1) * band_size, n_freq_bins)
            bands[i] = np.mean(magnitude[start:end], axis=0)
        
        return bands
    
    def normalize_magnitude(self, magnitude: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """Normalize magnitude for encoding, return min/max for decoding"""
        mag_min = magnitude.min()
        mag_max = magnitude.max()
        
        if mag_max - mag_min > 0:
            normalized = (magnitude - mag_min) / (mag_max - mag_min)
        else:
            normalized = np.zeros_like(magnitude)
            
        return normalized, mag_min, mag_max
    
    def denormalize_magnitude(self, normalized: np.ndarray, mag_min: float, mag_max: float) -> np.ndarray:
        """Denormalize magnitude from encoded values"""
        return normalized * (mag_max - mag_min) + mag_min
    
    def normalize_phase(self, phase: np.ndarray) -> np.ndarray:
        """Normalize phase from [-pi, pi] to [0, 1] for encoding"""
        return (phase + np.pi) / (2 * np.pi)
    
    def denormalize_phase(self, normalized_phase: np.ndarray) -> np.ndarray:
        """Denormalize phase from [0, 1] back to [-pi, pi]"""
        return normalized_phase * (2 * np.pi) - np.pi


class AudioVisualEncoder:
    """Encodes audio data into visual representation"""
    
    def __init__(self, processor: AudioProcessor):
        self.processor = processor
        self.metadata = {}
        
    def encode(self, audio_path: str) -> dict:
        """
        Encode audio file into visual data structure
        
        Returns dict containing all data needed for visualization AND reconstruction
        """
        # Load audio
        y, sr = self.processor.load_audio(audio_path)
        
        # Get STFT
        magnitude, phase = self.processor.audio_to_stft(y)
        
        # Normalize for visual encoding
        norm_mag, mag_min, mag_max = self.processor.normalize_magnitude(magnitude)
        norm_phase = self.processor.normalize_phase(phase)
        
        # Get frequency bands for visual bars
        bands = self.processor.get_frequency_bands(magnitude)
        norm_bands, bands_min, bands_max = self.processor.normalize_magnitude(bands)
        
        # Store all data
        encoded_data = {
            'magnitude': norm_mag,
            'phase': norm_phase,
            'bands': norm_bands,
            'mag_min': mag_min,
            'mag_max': mag_max,
            'bands_min': bands_min,
            'bands_max': bands_max,
            'sr': sr,
            'n_fft': self.processor.n_fft,
            'hop_length': self.processor.hop_length,
            'n_frames': magnitude.shape[1],
            'n_freq_bins': magnitude.shape[0],
            'duration': len(y) / sr,
            'audio_length': len(y)
        }
        
        return encoded_data


class AudioVisualDecoder:
    """Decodes visual representation back to audio"""
    
    def __init__(self, processor: AudioProcessor):
        self.processor = processor
        
    def decode(self, encoded_data: dict) -> np.ndarray:
        """
        Decode visual data back to audio
        This is EXACT reconstruction using stored magnitude and phase
        """
        # Denormalize magnitude
        magnitude = self.processor.denormalize_magnitude(
            encoded_data['magnitude'],
            encoded_data['mag_min'],
            encoded_data['mag_max']
        )
        
        # Denormalize phase
        phase = self.processor.denormalize_phase(encoded_data['phase'])
        
        # Reconstruct audio
        y = self.processor.stft_to_audio(magnitude, phase)
        
        return y
    
    def save_decoded_audio(self, encoded_data: dict, output_path: str):
        """Decode and save audio to file"""
        y = self.decode(encoded_data)
        self.processor.save_audio(y, output_path, encoded_data['sr'])
        return output_path
