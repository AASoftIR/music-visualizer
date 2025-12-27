"""
Video Data Codec - Lossless Edition
Uses FFV1 lossless codec to embed audio data perfectly in video
The data frames at the start contain all audio information
"""

import numpy as np
import cv2
import json
import zlib
import base64
from typing import Optional, Callable
import os


class LosslessDataCodec:
    """
    Encodes data into video frames using LOSSLESS video codec (FFV1)
    This ensures perfect reconstruction of the hidden data
    """
    
    VERSION = 8
    
    def __init__(self, width: int = 1920, height: int = 1080):
        self.width = width
        self.height = height
        # 3 bytes per pixel (RGB), minus border area
        self.bytes_per_frame = (width - 20) * (height - 20) * 3
        
    def encode_data(self, data: bytes) -> list:
        """Encode bytes into video frames"""
        frames = []
        
        # Add magic header and length
        header = b'MVCR' + len(data).to_bytes(4, 'little')
        full_data = header + data
        
        # Calculate frames needed
        frames_needed = (len(full_data) + self.bytes_per_frame - 1) // self.bytes_per_frame
        
        print(f"Encoding {len(full_data)} bytes into {frames_needed} frames (lossless)")
        
        # Pad data
        padded_length = frames_needed * self.bytes_per_frame
        padded_data = full_data + b'\x00' * (padded_length - len(full_data))
        
        # Create frames
        for frame_idx in range(frames_needed):
            start = frame_idx * self.bytes_per_frame
            end = start + self.bytes_per_frame
            frame_data = padded_data[start:end]
            
            frame = self._encode_frame(frame_data, frame_idx)
            frames.append(frame)
        
        return frames
    
    def _encode_frame(self, data: bytes, frame_idx: int) -> np.ndarray:
        """Encode bytes directly into frame pixels"""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Fill border with marker color (green)
        frame[0:10, :] = [0, 255, 0]  # Top
        frame[-10:, :] = [0, 255, 0]  # Bottom
        frame[:, 0:10] = [0, 255, 0]  # Left
        frame[:, -10:] = [0, 255, 0]  # Right
        
        # Fill interior with data
        data_area = frame[10:-10, 10:-10]
        flat_size = data_area.shape[0] * data_area.shape[1] * 3
        
        # Pad or truncate data
        if len(data) < flat_size:
            data = data + b'\x00' * (flat_size - len(data))
        
        # Reshape data into frame
        arr = np.frombuffer(data[:flat_size], dtype=np.uint8).copy()
        data_area[:] = arr.reshape(data_area.shape)
        
        return frame
    
    def decode_frames(self, frames: list) -> bytes:
        """Decode bytes from video frames"""
        all_data = b''
        
        for frame in frames:
            data_area = frame[10:-10, 10:-10]
            frame_bytes = data_area.tobytes()
            all_data += frame_bytes
        
        # Check magic and extract length
        if all_data[:4] != b'MVCR':
            raise ValueError("Invalid data format - magic bytes not found")
        
        length = int.from_bytes(all_data[4:8], 'little')
        print(f"Extracted {length} bytes from {len(frames)} frames")
        
        return all_data[8:8 + length]
    
    def is_data_frame(self, frame: np.ndarray) -> bool:
        """Check if frame is a data frame (has green border)"""
        # Check top border
        top = frame[0:10, 20:-20]
        g = np.mean(top[:, :, 1])
        r = np.mean(top[:, :, 2])
        b = np.mean(top[:, :, 0])
        
        # Green border: high G, low R and B
        return g > 200 and r < 100 and b < 100


class AudioDataEncoder:
    """Encodes audio data with compression"""
    
    @staticmethod
    def encode(encoded_data: dict) -> bytes:
        """Compress audio data"""
        magnitude = encoded_data['magnitude'].astype(np.float16)
        phase = encoded_data['phase'].astype(np.float16)
        
        metadata = {
            'version': LosslessDataCodec.VERSION,
            'mag_min': float(encoded_data['mag_min']),
            'mag_max': float(encoded_data['mag_max']),
            'sr': int(encoded_data['sr']),
            'n_fft': int(encoded_data['n_fft']),
            'hop_length': int(encoded_data['hop_length']),
            'n_frames': int(encoded_data['n_frames']),
            'n_freq_bins': int(encoded_data['n_freq_bins']),
            'duration': float(encoded_data['duration']),
            'mag_shape': list(magnitude.shape),
            'phase_shape': list(phase.shape),
        }
        
        mag_compressed = zlib.compress(magnitude.tobytes(), level=9)
        phase_compressed = zlib.compress(phase.tobytes(), level=9)
        
        metadata['mag_b64'] = base64.b64encode(mag_compressed).decode('ascii')
        metadata['phase_b64'] = base64.b64encode(phase_compressed).decode('ascii')
        
        json_str = json.dumps(metadata, separators=(',', ':'))
        return zlib.compress(json_str.encode('utf-8'), level=9)
    
    @staticmethod
    def decode(data: bytes) -> dict:
        """Decompress audio data"""
        json_str = zlib.decompress(data).decode('utf-8')
        metadata = json.loads(json_str)
        
        mag_compressed = base64.b64decode(metadata['mag_b64'])
        phase_compressed = base64.b64decode(metadata['phase_b64'])
        
        mag_bytes = zlib.decompress(mag_compressed)
        phase_bytes = zlib.decompress(phase_compressed)
        
        magnitude = np.frombuffer(mag_bytes, dtype=np.float16).astype(np.float64)
        phase = np.frombuffer(phase_bytes, dtype=np.float16).astype(np.float64)
        
        magnitude = magnitude.reshape(tuple(metadata['mag_shape']))
        phase = phase.reshape(tuple(metadata['phase_shape']))
        
        return {
            'magnitude': magnitude,
            'phase': phase,
            'mag_min': metadata['mag_min'],
            'mag_max': metadata['mag_max'],
            'sr': metadata['sr'],
            'n_fft': metadata['n_fft'],
            'hop_length': metadata['hop_length'],
            'n_frames': metadata['n_frames'],
            'n_freq_bins': metadata['n_freq_bins'],
            'duration': metadata['duration'],
        }


class FastVideoExporter:
    """Exports video with LOSSLESS data frames"""
    
    def __init__(self):
        self.progress_callback: Optional[Callable[[float, str], None]] = None
        self.cancelled = False
        
    def export_reversible_video(self,
                                 encoded_data: dict,
                                 output_path: str,
                                 audio_path: Optional[str] = None,
                                 width: int = 1920,
                                 height: int = 1080,
                                 fps: int = 30,
                                 color_mode: str = 'rainbow') -> str:
        """Export video with lossless data frames"""
        from visualizer import VisualizationEngine
        
        # Use AVI container for FFV1 lossless codec
        if not output_path.lower().endswith('.avi'):
            output_path = output_path.rsplit('.', 1)[0] + '.avi'
        
        if self.progress_callback:
            self.progress_callback(0.0, "Compressing audio data...")
        
        # Encode audio data
        audio_bytes = AudioDataEncoder.encode(encoded_data)
        print(f"Compressed audio: {len(audio_bytes)} bytes ({len(audio_bytes)/1024/1024:.2f} MB)")
        
        # Create lossless codec
        codec = LosslessDataCodec(width, height)
        
        if self.progress_callback:
            self.progress_callback(0.05, "Creating data frames...")
        
        # Create data frames
        data_frames = codec.encode_data(audio_bytes)
        n_data_frames = len(data_frames)
        print(f"Data frames: {n_data_frames}")
        
        # Generate visualization bands
        if 'bands' not in encoded_data:
            from audio_processor import AudioProcessor
            processor = AudioProcessor()
            encoded_data['bands'] = processor.get_frequency_bands(
                processor.denormalize_magnitude(
                    encoded_data['magnitude'],
                    encoded_data['mag_min'],
                    encoded_data['mag_max']
                )
            )
            bands_min = encoded_data['bands'].min()
            bands_max = encoded_data['bands'].max()
            if bands_max > bands_min:
                encoded_data['bands'] = (encoded_data['bands'] - bands_min) / (bands_max - bands_min)
        
        # Create visualization engine
        engine = VisualizationEngine(width, height, 64)
        engine.set_color_mode(color_mode)
        
        # Calculate frames
        source_fps = encoded_data['sr'] / encoded_data['hop_length']
        duration = encoded_data['duration']
        total_viz_frames = int(duration * fps)
        
        if self.progress_callback:
            self.progress_callback(0.1, "Creating video with lossless codec...")
        
        # Create video writer with FFV1 lossless codec
        # FFV1 preserves exact pixel values - essential for data recovery
        fourcc = cv2.VideoWriter_fourcc(*'FFV1')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not writer.isOpened():
            # Fallback to RGBA if FFV1 not available
            print("FFV1 not available, trying RGBA...")
            fourcc = cv2.VideoWriter_fourcc(*'RGBA')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not writer.isOpened():
            raise RuntimeError("Failed to create video writer")
        
        try:
            # Write data frames
            if self.progress_callback:
                self.progress_callback(0.15, "Writing data frames...")
            
            for frame in data_frames:
                writer.write(frame)
            
            # Write visualization frames
            if self.progress_callback:
                self.progress_callback(0.2, "Rendering visualization...")
            
            bands = encoded_data['bands']
            
            for frame_num in range(total_viz_frames):
                if self.cancelled:
                    break
                
                time_pos = frame_num / fps
                source_frame_idx = int(time_pos * source_fps)
                source_frame_idx = min(source_frame_idx, bands.shape[1] - 1)
                
                engine.update(bands[:, source_frame_idx])
                frame = engine.render_frame()
                writer.write(frame)
                
                if frame_num % 30 == 0 and self.progress_callback:
                    progress = 0.2 + 0.75 * (frame_num / total_viz_frames)
                    self.progress_callback(progress, f"Frame {frame_num}/{total_viz_frames}")
            
            writer.release()
            
            if self.progress_callback:
                self.progress_callback(1.0, "Complete!")
            
            return output_path
            
        except Exception as e:
            writer.release()
            raise e
    
    def cancel(self):
        self.cancelled = True


class VideoDecoder:
    """Decodes lossless data from video"""
    
    def decode_video(self, video_path: str, progress_callback: Optional[Callable] = None) -> dict:
        """Extract audio data from video"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError("Failed to open video")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        codec = LosslessDataCodec(width, height)
        
        if progress_callback:
            progress_callback(0.1, "Reading data frames...")
        
        try:
            data_frames = []
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if codec.is_data_frame(frame):
                    data_frames.append(frame)
                else:
                    break
                
                if progress_callback and len(data_frames) % 5 == 0:
                    progress_callback(0.2, f"Reading frame {len(data_frames)}...")
            
            cap.release()
            
            if not data_frames:
                raise ValueError(
                    "No data frames found in this video!\n\n"
                    "This video was not created by Music Visual Converter,\n"
                    "or has been re-encoded with a lossy codec."
                )
            
            print(f"Found {len(data_frames)} data frames")
            
            if progress_callback:
                progress_callback(0.5, "Decoding data...")
            
            audio_bytes = codec.decode_frames(data_frames)
            
            if progress_callback:
                progress_callback(0.8, "Decompressing audio...")
            
            encoded_data = AudioDataEncoder.decode(audio_bytes)
            
            if progress_callback:
                progress_callback(1.0, "Complete!")
            
            return encoded_data
            
        except Exception as e:
            cap.release()
            raise e
    
    def extract_and_save_audio(self, video_path: str, output_path: str,
                                progress_callback: Optional[Callable] = None) -> str:
        """Extract and save audio from video"""
        from audio_processor import AudioProcessor, AudioVisualDecoder
        
        encoded_data = self.decode_video(video_path, progress_callback)
        
        processor = AudioProcessor(
            n_fft=encoded_data['n_fft'],
            hop_length=encoded_data['hop_length'],
            sr=encoded_data['sr']
        )
        decoder = AudioVisualDecoder(processor)
        decoder.save_decoded_audio(encoded_data, output_path)
        
        return output_path
