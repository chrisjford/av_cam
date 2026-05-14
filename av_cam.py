import av
import numpy as np
import time
import threading
from queue import Queue
from typing import Optional, Tuple


class AVCam:
    """
    A wrapper class for high-speed USB camera setup using PyAV.
    Provides methods to initialize the camera and retrieve frames in OpenCV-friendly format.
    """

    def __init__(
        self,
        camera_name: str = "HD USB Camera",
        video_size: str = "1920x1080",
        framerate: str = "120",
        exposure: str = "-7",
        use_threading: bool = False,
        queue_size: int = 30,
    ):
        """
        Initialize the camera wrapper.

        Args:
            camera_name: Name of the USB camera device (DirectShow format)
            video_size: Resolution in WxH format (e.g., "1920x1080")
            framerate: Frame rate as string (e.g., "120")
            exposure: Exposure value (e.g., "-7")
            use_threading: If True, run capture in background thread with frame buffering
            queue_size: Maximum number of frames to buffer (only used if use_threading=True)
        """
        self.camera_name = camera_name
        self.video_size = video_size
        self.framerate = framerate
        self.exposure = exposure

        self.container: Optional[av.container.Container] = None
        self.stream: Optional[av.video.stream.VideoStream] = None
        self.frame_iterator = None

        # FPS tracking
        self.frame_count = 0
        self.fps_start_time = time.perf_counter()
        self.current_fps = 0.0

        # Threading
        self.use_threading = use_threading
        self.frame_queue: Queue = Queue(maxsize=queue_size)
        self.capture_thread: Optional[threading.Thread] = None
        self.stop_capture_event = threading.Event()
        self.capture_running = False

    def open(self) -> bool:
        """
        Open and initialize the camera.

        Returns:
            True if camera opened successfully, False otherwise
        """
        try:
            self.container = av.open(
                format="dshow",
                file=self.camera_name,
                options={
                    "video_size": self.video_size,
                    "framerate": self.framerate,
                    "exposure": self.exposure,
                },
            )
            self.stream = self.container.streams.video[0]
            self.frame_iterator = self.container.decode(self.stream)

            if self.use_threading:
                self._start_capture_thread()

            return True
        except Exception as e:
            print(f"Error opening camera: {e}")
            return False

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Get the next frame from the camera in OpenCV-friendly format (BGR numpy array).

        Returns:
            Frame as numpy array in BGR format, or None if no frame available
        """
        if self.use_threading:
            return self._get_frame_from_queue()
        else:
            return self._get_frame_direct()

    def _get_frame_direct(self) -> Optional[np.ndarray]:
        """Get frame directly from camera (non-threaded mode)."""
        if self.frame_iterator is None:
            return None

        try:
            frame = next(self.frame_iterator)
            img = frame.to_ndarray(format="bgr24")
            self._update_fps()
            return img
        except StopIteration:
            return None
        except Exception as e:
            print(f"Error getting frame: {e}")
            return None

    def _get_frame_from_queue(self) -> Optional[np.ndarray]:
        """Get frame from the queue (threaded mode)."""
        try:
            # Non-blocking get with timeout to allow responsive shutdown
            img = self.frame_queue.get(timeout=0.1)
            self._update_fps()
            return img
        except:
            return None

    def _update_fps(self) -> None:
        """Update FPS counter."""
        self.frame_count += 1
        elapsed = time.perf_counter() - self.fps_start_time

        if elapsed >= 1.0:
            self.current_fps = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_start_time = time.perf_counter()

    def _start_capture_thread(self) -> None:
        """Start the background capture thread."""
        if self.capture_running:
            return

        self.stop_capture_event.clear()
        self.capture_thread = threading.Thread(
            target=self._capture_worker, daemon=True
        )
        self.capture_running = True
        self.capture_thread.start()

    def _capture_worker(self) -> None:
        """Background worker thread that continuously captures frames into queue."""
        try:
            while not self.stop_capture_event.is_set():
                try:
                    frame = next(self.frame_iterator)
                    img = frame.to_ndarray(format="bgr24")

                    # Drop oldest frame if queue is full
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except:
                            pass

                    self.frame_queue.put(img, block=False)
                except StopIteration:
                    break
                except Exception as e:
                    print(f"Error in capture worker: {e}")
                    break
        finally:
            self.capture_running = False

    def _stop_capture_thread(self) -> None:
        """Stop the background capture thread."""
        if not self.capture_running:
            return

        self.stop_capture_event.set()
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)
        self.capture_running = False

    def get_fps(self) -> float:
        """
        Get the current frames per second.

        Returns:
            Current FPS value
        """
        return self.current_fps

    def get_frame_with_fps(self) -> Tuple[Optional[np.ndarray], float]:
        """
        Get the next frame along with current FPS.

        Returns:
            Tuple of (frame as numpy array, current FPS) or (None, 0.0) if no frame
        """
        frame = self.get_frame()
        return frame, self.current_fps

    def close(self) -> None:
        """Close the camera and clean up resources."""
        if self.use_threading:
            self._stop_capture_thread()

        if self.container:
            self.container.close()
            self.container = None
            self.stream = None
            self.frame_iterator = None

    def __enter__(self):
        """Context manager entry."""
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
