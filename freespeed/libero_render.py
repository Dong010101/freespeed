"""Explicit rasterization setting; no image rounding, tolerance or pixel edits."""


def configure_rendering(env):
    from OpenGL import GL
    env.sim._render_context_offscreen.gl_ctx.make_current()
    GL.glDisable(GL.GL_DITHER)
    if GL.glIsEnabled(GL.GL_DITHER):
        raise RuntimeError('failed to disable GL color dithering')
    return {'color_dither': False, 'multisample': bool(GL.glIsEnabled(GL.GL_MULTISAMPLE)),
            'vendor': GL.glGetString(GL.GL_VENDOR).decode(),
            'renderer': GL.glGetString(GL.GL_RENDERER).decode(),
            'version': GL.glGetString(GL.GL_VERSION).decode(),
            'pixels': 'native render; no post-render quantization or tolerance'}
