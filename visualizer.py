"""
Optimized Real-time Visualization Module
Faster rendering with numpy vectorization
"""

import numpy as np
import colorsys
from typing import List, Tuple, Optional
import cv2


class VisualizationEngine:
    """
    Optimized real-time visualization engine for audio bars
    Uses vectorized numpy operations for speed
    """
    
    def __init__(self, width: int = 1280, height: int = 720, n_bars: int = 64):
        self.width = width
        self.height = height
        self.n_bars = n_bars
        
        # Animation state
        self.current_heights = np.zeros(n_bars)
        self.velocity = np.zeros(n_bars)
        
        # Pre-calculate bar positions
        self.bar_width = width // (n_bars + 1)
        self.spacing = self.bar_width // 4
        self.actual_bar_width = self.bar_width - self.spacing
        self.max_bar_height = int(height * 0.7)
        self.bottom_y = int(height * 0.85)
        
        # Pre-calculate x positions
        self.x_positions = np.array([self.spacing + i * self.bar_width for i in range(n_bars)])
        
        # Visual settings
        self.spring_constant = 0.4
        self.damping = 0.65
        
        # Color scheme
        self.color_mode = 'rainbow'
        self.glow_intensity = 0.4
        self.particle_enabled = False  # Disabled for speed
        
        # Pre-generate color LUT
        self._generate_color_lut()
        
        # Pre-allocate frame buffer
        self._frame_buffer = np.zeros((height, width, 3), dtype=np.uint8)
        self._background = self._create_background()
        
    def _generate_color_lut(self):
        """Pre-generate color lookup table for all bars"""
        self.color_lut = np.zeros((self.n_bars, 11, 3), dtype=np.uint8)  # 11 intensity levels
        
        for i in range(self.n_bars):
            ratio = i / self.n_bars
            for intensity_idx in range(11):
                intensity = intensity_idx / 10.0
                color = self._get_color_for_mode(ratio, intensity)
                self.color_lut[i, intensity_idx] = color
    
    def _get_color_for_mode(self, ratio: float, intensity: float) -> Tuple[int, int, int]:
        """Get BGR color based on mode"""
        if self.color_mode == 'rainbow':
            h, s, v = ratio, 0.85, 0.5 + intensity * 0.5
        elif self.color_mode == 'fire':
            h, s, v = 0.05 + ratio * 0.1, 0.9, 0.5 + intensity * 0.5
        elif self.color_mode == 'ocean':
            h, s, v = 0.5 + ratio * 0.15, 0.75, 0.4 + intensity * 0.6
        elif self.color_mode == 'neon':
            h, s, v = (ratio * 0.8 + 0.8) % 1.0, 1.0, 0.6 + intensity * 0.4
        else:
            h, s, v = ratio, 0.85, 0.5 + intensity * 0.5
        
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        return (int(b * 255), int(g * 255), int(r * 255))
    
    def _create_background(self) -> np.ndarray:
        """Create static background gradient"""
        bg = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Vertical gradient (dark blue to black)
        for y in range(self.height):
            ratio = 1 - (y / self.height)
            bg[y, :] = [int(20 * ratio), int(10 * ratio), int(30 * ratio)]
        
        return bg
        
    def update(self, band_values: np.ndarray):
        """Update visualization with new band values (vectorized)"""
        # Ensure correct size
        if len(band_values) != self.n_bars:
            # Resample to match
            indices = np.linspace(0, len(band_values) - 1, self.n_bars).astype(int)
            band_values = band_values[indices]
        
        # Spring physics (vectorized)
        target = np.clip(band_values, 0, 1)
        acceleration = (target - self.current_heights) * self.spring_constant
        self.velocity = self.velocity * self.damping + acceleration
        self.current_heights = np.clip(self.current_heights + self.velocity, 0, 1)
    
    def render_frame(self) -> np.ndarray:
        """Render current state to numpy array (BGR format) - optimized"""
        # Start with background
        frame = self._background.copy()
        
        # Calculate bar heights
        bar_heights = (self.current_heights * self.max_bar_height).astype(int)
        
        # Draw bars (optimized loop)
        for i in range(self.n_bars):
            bar_height = bar_heights[i]
            if bar_height < 2:
                continue
            
            x = self.x_positions[i]
            y_top = self.bottom_y - bar_height
            y_bottom = self.bottom_y
            
            # Get color based on intensity
            intensity_idx = min(10, int(self.current_heights[i] * 10))
            color = tuple(map(int, self.color_lut[i, intensity_idx]))
            
            # Draw glow (simplified - just one layer)
            if self.glow_intensity > 0.2:
                glow_color = tuple(int(c * 0.3) for c in color)
                cv2.rectangle(frame,
                            (max(0, x - 3), max(0, y_top - 3)),
                            (min(self.width, x + self.actual_bar_width + 3), y_bottom),
                            glow_color, -1)
            
            # Draw main bar
            cv2.rectangle(frame, (x, y_top), (x + self.actual_bar_width, y_bottom), color, -1)
            
            # Draw bright cap
            cap_color = tuple(min(255, int(c * 1.4)) for c in color)
            cv2.rectangle(frame, (x, y_top), (x + self.actual_bar_width, y_top + 3), cap_color, -1)
        
        # Apply simple glow (fast blur blend)
        if self.glow_intensity > 0.3:
            blurred = cv2.GaussianBlur(frame, (15, 15), 0)
            frame = cv2.addWeighted(frame, 1.0, blurred, self.glow_intensity * 0.5, 0)
        
        return frame
    
    def set_color_mode(self, mode: str):
        """Set color scheme and regenerate LUT"""
        self.color_mode = mode
        self._generate_color_lut()


class VisualizationPlayer:
    """
    Plays visualization synchronized with encoded audio data
    """
    
    def __init__(self, encoded_data: dict, engine: VisualizationEngine):
        self.encoded_data = encoded_data
        self.engine = engine
        self.bands = encoded_data['bands']
        self.n_frames = self.bands.shape[1]
        self.fps = encoded_data['sr'] / encoded_data['hop_length']
        self.frame_duration = 1.0 / self.fps
        
        self.current_frame_idx = 0
        self.playing = False
        self.loop = False
        
    def get_frame(self, frame_idx: int) -> np.ndarray:
        """Get visualization frame at specific index"""
        if 0 <= frame_idx < self.n_frames:
            self.engine.update(self.bands[:, frame_idx])
        return self.engine.render_frame()
    
    def get_current_frame(self) -> np.ndarray:
        """Get current frame"""
        return self.get_frame(self.current_frame_idx)
    
    def next_frame(self) -> Optional[np.ndarray]:
        """Advance to next frame"""
        if self.current_frame_idx < self.n_frames - 1:
            self.current_frame_idx += 1
        elif self.loop:
            self.current_frame_idx = 0
        return self.get_current_frame()
    
    def seek(self, position: float):
        """Seek to position (0.0 to 1.0)"""
        self.current_frame_idx = int(position * (self.n_frames - 1))
    
    def seek_time(self, time_seconds: float):
        """Seek to specific time"""
        frame_idx = int(time_seconds * self.fps)
        self.current_frame_idx = min(max(0, frame_idx), self.n_frames - 1)
    
    def get_duration(self) -> float:
        """Get duration in seconds"""
        return self.encoded_data['duration']
    
    def get_current_time(self) -> float:
        """Get current time in seconds"""
        return self.current_frame_idx / self.fps
    
    def get_progress(self) -> float:
        """Get progress (0.0 to 1.0)"""
        return self.current_frame_idx / max(1, self.n_frames - 1)
