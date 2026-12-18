"""Display the encoded BGR frames in a separate WSLg process."""
import os
from pathlib import Path
import subprocess
import sys


def add_preview_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preview", dest="preview", action="store_true", help="Show recording frames live")
    group.add_argument("--no-preview", dest="preview", action="store_false", help="Record without a window")
    parser.set_defaults(preview=os.name == "nt" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")))


class PreviewWriter:
    def __init__(self, writer, enabled):
        self.writer = writer
        self.enabled = enabled
        self.process = None

    def write(self, frame):
        if self.writer is not None:
            self.writer.write(frame)
        if not self.enabled:
            return
        try:
            if self.process is None:
                height, width = frame.shape[:2]
                self.process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), str(width), str(height)],
                    stdin=subprocess.PIPE,
                )
            self.process.stdin.write(frame.tobytes())
        except OSError:
            self.enabled = False
            print("Preview closed or unavailable. Simulation continues.", flush=True)

    def release(self):
        if self.writer is not None:
            self.writer.release()
        if self.process is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def show_frames(width, height):
    if sys.platform.startswith("linux"):
        os.environ["PYOPENGL_PLATFORM"] = "glx"
    import glfw
    from OpenGL import GL

    if not glfw.init():
        sys.exit("Preview unavailable. Check WSLg display.")
    try:
        window = glfw.create_window(width, height, "RobotLab recording", None, None)
        if not window:
            sys.exit("Could not open the recording preview.")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        while not glfw.window_should_close(window):
            data = sys.stdin.buffer.read(width * height * 3)
            if len(data) != width * height * 3:
                break
            w, h = glfw.get_framebuffer_size(window)
            GL.glViewport(0, 0, w, h)
            GL.glWindowPos2i(0, h)
            GL.glPixelZoom(w / width, -h / height)
            GL.glDrawPixels(width, height, GL.GL_BGR, GL.GL_UNSIGNED_BYTE, data)
            glfw.swap_buffers(window)
            glfw.poll_events()
            if any(glfw.get_key(window, key) == glfw.PRESS for key in (glfw.KEY_ESCAPE, glfw.KEY_Q)):
                break
    finally:
        glfw.terminate()


if __name__ == "__main__":
    show_frames(int(sys.argv[1]), int(sys.argv[2]))
