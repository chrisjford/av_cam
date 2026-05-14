import cv2
from av_cam import AVCam

def example_async():
    with AVCam(
        camera_name="HD USB Camera",
        video_size="1920x1080",
        framerate="120",
        exposure="-7",
        use_threading=True,
        queue_size=30,
    ) as cam:
        
        if not cam.open():
            print("Failed to open camera")
            return
        
        frame_count = 0
        max_frames = 500
        
        while frame_count < max_frames:
            frame = cam.get_frame()
            
            if frame is None:
                continue
            
            fps = cam.get_fps()
            
            # Add text to frame
            text = f"FPS: {fps:.2f} | Frame: {frame_count}"
            cv2.putText(
                frame,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            
            cv2.imshow("Camera - Context Manager", frame)
            
            frame_count += 1
            
            # Press ESC to quit early
            if cv2.waitKey(1) == 27:
                break
        
        print(f"Captured {frame_count} frames")
    
    cv2.destroyAllWindows()
    print("Context manager example finished")

if __name__ == "__main__":
    example_async()


