package com.wiggleplay.app.gl;

import com.wiggleplay.app.core.GameView;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.opengl.GLES20;
import android.opengl.GLSurfaceView;
import android.opengl.GLUtils;
import android.util.Log;

import java.io.IOException;
import java.io.InputStream;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/**
 * Draws the 3D world with OpenGL ES 2.0 on the GL thread. The main thread talks to it through the
 * synchronized setters ({@link #setSky}, {@link #setFog}, {@link #setViewports}, {@link #setCamera},
 * {@link #submit}); meshes and static chunks arrive through {@code queueEvent}. {@link #onDrawFrame} does not
 * allocate (everything is preallocated); uploads of new meshes, the shader and the texture happen on the first
 * frame that needs them.
 *
 * <p>Draw order per viewport: clear (sky colour and depth), static chunks (frustum culled, near to far),
 * opaque dynamic items, then translucent flat items (depth test on, depth write off, blending on).
 * A flat item is translucent when bits 24..31 of its colour hold an alpha from 1 to 254; 0 and 255 mean opaque.
 */
public final class GlRenderer implements GLSurfaceView.Renderer {

    private static final String TAG = "WigglePlayGL";
    static final float NEAR = 0.3f;
    static final float FAR = 60f;
    private static final float[] UP = {0f, 1f, 0f};
    private static final float[] IDENTITY = new float[16];
    private static final float SUN_LEN = (float) Math.sqrt(Shaders.SUN_X * Shaders.SUN_X
            + Shaders.SUN_Y * Shaders.SUN_Y + Shaders.SUN_Z * Shaders.SUN_Z);
    /** Fog distance of an item drawn without fog (far beyond anything in the scene). */
    private static final float NO_FOG = 1e6f;

    static {
        Mat4.identity(IDENTITY);
    }

    // ---- <plain-java> (no Android classes inside: the unit tests extract and run this part) ----

    /** Opacity of an item from its colour: bits 24..31 are the alpha, where 0 and 255 both mean fully opaque. */
    /** A textured (not flat) item whose colour has this in bits 24..31 is painted: texture brightness times the colour. */
    public static final int TINT_FLAG = 1;
    /** Body colour of each truck in colormap.png: hue (0..1), hue window, brightness. */
    private static final float[][] BODY_SRC = {
        {42f / 360f, 7f / 360f, 1.0f}, {13f / 360f, 9f / 360f, 0.98f}, {154f / 360f, 12f / 360f, 0.61f}, {262f / 360f, 12f / 360f, 0.89f}};

    static float alphaOf(int colorRgb) {
        int a = (colorRgb >>> 24) & 0xFF;
        return (a == 0 || a == 255) ? 1f : a / 255f;
    }

    /**
     * Hands render lists from the main thread to the GL thread without allocating: {@link #submit} copies into
     * a back list under a lock; {@link #acquire} (GL thread) swaps in the newest submitted list.
     */
    static final class DoubleBuffer {
        private final Object lock = new Object();
        private RenderList front;
        private RenderList back;
        private boolean fresh;

        DoubleBuffer(int capacity) {
            front = new RenderList(capacity);
            back = new RenderList(capacity);
        }

        /**
         * Copies a list into the back buffer; the newest submission wins. Main thread.
         * @param src the list to copy (not kept)
         */
        void submit(RenderList src) {
            synchronized (lock) {
                back.copyFrom(src);
                fresh = true;
            }
        }

        /**
         * The list to draw: the newest submitted one, or the previous one if nothing new came. GL thread only;
         * the returned list stays valid and unchanged until the next call.
         * @return the list
         */
        RenderList acquire() {
            synchronized (lock) {
                if (fresh) {
                    RenderList t = front;
                    front = back;
                    back = t;
                    fresh = false;
                }
                return front;
            }
        }

        /** Empties both lists. */
        void clear() {
            synchronized (lock) {
                front.begin();
                back.begin();
                fresh = false;
            }
        }
    }

    /** The six planes of a view frustum, for culling spheres. */
    static final class Frustum {
        private final float[] p = new float[24];

        /**
         * Reads the planes out of a combined projection * view matrix (column-major).
         * @param m the matrix
         */
        void set(float[] m) {
            plane(0, m[3] + m[0], m[7] + m[4], m[11] + m[8], m[15] + m[12]);   // left
            plane(1, m[3] - m[0], m[7] - m[4], m[11] - m[8], m[15] - m[12]);   // right
            plane(2, m[3] + m[1], m[7] + m[5], m[11] + m[9], m[15] + m[13]);   // bottom
            plane(3, m[3] - m[1], m[7] - m[5], m[11] - m[9], m[15] - m[13]);   // top
            plane(4, m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]);  // near
            plane(5, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);  // far
        }

        private void plane(int i, float a, float b, float c, float d) {
            float len = (float) Math.sqrt(a * a + b * b + c * c);
            int o = i * 4;
            p[o] = a / len;
            p[o + 1] = b / len;
            p[o + 2] = c / len;
            p[o + 3] = d / len;
        }

        /**
         * Whether a sphere is at least partly inside.
         * @param x centre x
         * @param y centre y
         * @param z centre z
         * @param r radius
         * @return false if the sphere is entirely outside one plane
         */
        boolean sphereVisible(float x, float y, float z, float r) {
            for (int i = 0; i < 24; i += 4) {
                if (p[i] * x + p[i + 1] * y + p[i + 2] * z + p[i + 3] < -r) return false;
            }
            return true;
        }
    }

    // ---- </plain-java> ----

    private final Context context;
    private final GlStats stats;

    // shared with the main thread (guarded by lock)
    private final Object lock = new Object();
    private final DoubleBuffer items = new DoubleBuffer(1024);
    private int skyRgb = 0xA8DDF2;
    private int fogRgb = -1;   // -1: the fog colour is the sky colour
    private final float[] sun = {Shaders.SUN_X / SUN_LEN, Shaders.SUN_Y / SUN_LEN, Shaders.SUN_Z / SUN_LEN};
    private float fogNear = 25f, fogFar = 55f;
    /** Hemisphere light: sky ambient, ground ambient, sun colour (the PLAIN look equals the old 0.62 + 0.38 * sun). */
    private final float[] skyAmb = {0.62f, 0.62f, 0.62f}, groundAmb = {0.62f, 0.62f, 0.62f}, sunColor = {0.38f, 0.38f, 0.38f};
    /** Chunks entirely farther than this from a viewport's eye are skipped; 0 = off. */
    private float chunkCull;
    private int viewports = 1;
    private final float[][] camEye = {{0f, 3f, -6f}, {0f, 3f, -6f}};
    private final float[][] camTarget = {{0f, 1f, 4f}, {0f, 1f, 4f}};
    private final float[] camFov = {60f, 60f};

    // GL thread only
    private final float[][] snapEye = new float[2][3];
    private final float[][] snapTarget = new float[2][3];
    private final float[] snapFov = new float[2];
    private int surfaceW, surfaceH;
    private int program, texture, detailTex;
    /** The 512x512 luminance detail atlas (GL thread; null = no detail), and the sky dome mesh (null = none). */
    private byte[] detailData;
    private GlMesh skyMesh;
    private int uSkyAmb, uGroundAmb, uSunColor, uUnlit, uDetailOn, uDetail;
    /** Swatches painted into the decoded colormap before it is uploaded; null = Kenney's colormap as it is. */
    private PaletteSwatches palette;
    private boolean programFailed;
    private int aPos, aNormal, aUv;
    private int uMvp, uModel, uSunDir, uEye, uFogNear, uFogFar, uTex, uFlat, uColor, uSrc, uFogColor, uAlpha;
    private GlMesh[] meshes = new GlMesh[0];
    private GlMesh[] chunks = new GlMesh[0];
    /** Static soft shadows, drawn after the chunks with multiply blending, and their bounding spheres. */
    private GlMesh[] shadows = new GlMesh[0];
    private float[] shadowSpheres = new float[0];
    private final ExtraProgram truckProgram = new ExtraProgram(TruckShader.VERTEX, TruckShader.FRAGMENT);
    private final ExtraProgram shadowProgram = new ExtraProgram(ShadowShader.VERTEX, ShadowShader.FRAGMENT);
    private final ExtraProgram glowProgram = new ExtraProgram(GlowShader.VERTEX, GlowShader.FRAGMENT);
    /** Static sunbeams, drawn last with additive blending, and their bounding spheres. */
    private GlMesh[] beams = new GlMesh[0];
    private float[] beamSpheres = new float[0];
    private int roadTex, uRoad, uZenith, uWet, uMist, uMotion, uRich, uRefl, uInvSize;
    /** The small off-screen picture the mirrored trucks are drawn into, half the surface size. */
    private int reflFbo, reflTex, reflDepth, reflW, reflH;
    /** How wet the road is and how thick the mist, 0..1 (guarded by {@link #lock}). */
    private float wet, mist;
    /** Where each viewport's eye was a frame ago, and when: the motion blur follows the camera's speed. */
    private final float[][] lastEye = new float[2][3];
    private long lastFrame;
    private final java.util.HashMap<String, Integer> truckTextures = new java.util.HashMap<>();
    private float[] spheres = new float[0];
    /** The chunk group of each chunk ({@link RenderToggles#groupOf}); the debug switches skip groups. */
    private int[] chunkGroup = new int[0];
    private volatile RenderToggles toggles;
    private int[] order = new int[0];
    private float[] dist = new float[0];
    private final float[] proj = new float[16], view = new float[16], vp = new float[16];
    private final float[] mvp = new float[16], model = new float[16];
    private final float[] mirrorEye = new float[3];
    private final Frustum frustum = new Frustum();
    private int cull = -1;

    /**
     * Creates the renderer.
     * @param context any context (the palette texture is read from its assets)
     * @param stats where the speed numbers go
     */
    GlRenderer(Context context, GlStats stats) {
        this.context = context;
        this.stats = stats;
    }

    // ---- main thread ----

    void setSky(int rgb) {
        synchronized (lock) {
            skyRgb = rgb;
        }
    }

    /** Sets the fog colour; a negative value makes it the sky colour again. */
    void setFogColor(int rgb) {
        synchronized (lock) {
            fogRgb = rgb < 0 ? -1 : rgb & 0xFFFFFF;
        }
    }

    /** Sets the sun direction (the way the light travels); the vector must already be normalised. */
    void setSunDir(float x, float y, float z) {
        synchronized (lock) {
            sun[0] = x;
            sun[1] = y;
            sun[2] = z;
        }
    }

    /** Sets the hemisphere light colours (each 0..1 rgb): the sky ambient, the ground ambient and the sun colour. */
    void setLight(float[] sky, float[] ground, float[] sun) {
        synchronized (lock) {
            System.arraycopy(sky, 0, skyAmb, 0, 3);
            System.arraycopy(ground, 0, groundAmb, 0, 3);
            System.arraycopy(sun, 0, sunColor, 0, 3);
        }
    }

    /** Back to the plain light of the old look (0.62 ambient, 0.38 sun) and no detail texture. */
    void resetLook() {
        synchronized (lock) {
            for (int i = 0; i < 3; i++) {
                skyAmb[i] = 0.62f;
                groundAmb[i] = 0.62f;
                sunColor[i] = 0.38f;
            }
        }
    }

    void setFog(float near, float far) {
        synchronized (lock) {
            fogNear = near;
            fogFar = Math.max(far, near + 0.01f);
        }
    }

    void setChunkCullDistance(float metres) {
        synchronized (lock) {
            chunkCull = Math.max(0f, metres);
        }
    }

    void setViewports(int n) {
        synchronized (lock) {
            viewports = n;
        }
    }

    void setCamera(int viewport, float[] eye, float[] target, float fovYDeg) {
        synchronized (lock) {
            System.arraycopy(eye, 0, camEye[viewport], 0, 3);
            System.arraycopy(target, 0, camTarget[viewport], 0, 3);
            camFov[viewport] = fovYDeg;
        }
    }

    void submit(RenderList list) {
        items.submit(list);
    }

    // ---- GL thread, called through queueEvent ----

    void setMesh(int id, GlMesh mesh) {
        if (id >= meshes.length) meshes = java.util.Arrays.copyOf(meshes, Math.max(id + 1, meshes.length * 2));
        if (meshes[id] != null && meshes[id].isUploaded()) meshes[id].release();
        meshes[id] = mesh;
    }

    /** Gives the renderer the debug switches (any thread). */
    void setToggles(RenderToggles t) {
        toggles = t;
    }

    void setChunks(GlMesh[] newChunks, float[] newSpheres, int[] groups) {
        for (GlMesh m : chunks) if (m != null) m.release();
        chunks = newChunks;
        spheres = newSpheres;
        chunkGroup = groups;
        order = new int[newChunks.length];
        dist = new float[newChunks.length];
    }

    void setBeams(GlMesh[] newBeams, float[] newSpheres) {
        for (GlMesh m : beams) if (m != null) m.release();
        beams = newBeams;
        beamSpheres = newSpheres;
    }

    void setWeather(float newWet, float newMist) {
        synchronized (lock) {
            wet = newWet;
            mist = newMist;
        }
    }

    void setShadows(GlMesh[] newShadows, float[] newSpheres) {
        for (GlMesh m : shadows) if (m != null) m.release();
        shadows = newShadows;
        shadowSpheres = newSpheres;
    }

    /**
     * Sets the swatches painted into the colormap (GL thread). When the texture is already uploaded it is thrown away and
     * uploaded again with the swatches at the next frame; after a lost context the swatches are painted again.
     */
    void setPalette(PaletteSwatches swatches) {
        palette = swatches;
        if (texture != 0) {
            GLES20.glDeleteTextures(1, new int[] {texture}, 0);
            texture = 0;
        }
    }

    /** Sets the detail atlas (GL thread; 512x512 luminance bytes, or null for none). Uploaded at the next frame. */
    void setDetail(byte[] atlas) {
        detailData = atlas;
        if (detailTex != 0) {
            GLES20.glDeleteTextures(1, new int[] {detailTex}, 0);
            detailTex = 0;
        }
    }

    /** Sets the sky dome mesh (GL thread; null removes it). */
    void setSkyMesh(GlMesh mesh) {
        if (skyMesh != null && skyMesh.isUploaded()) skyMesh.release();
        skyMesh = mesh;
    }

    /** Frees every GPU object (buffers, texture, shader) and forgets all meshes. */
    void releaseGl() {
        for (GlMesh m : meshes) if (m != null) m.release();
        for (GlMesh m : chunks) if (m != null) m.release();
        for (GlMesh m : shadows) if (m != null) m.release();
        shadows = new GlMesh[0];
        shadowSpheres = new float[0];
        for (GlMesh m : beams) if (m != null) m.release();
        beams = new GlMesh[0];
        beamSpheres = new float[0];
        glowProgram.delete();
        if (roadTex != 0) GLES20.glDeleteTextures(1, new int[] {roadTex}, 0);
        roadTex = 0;
        setWeather(0f, 0f);
        releaseReflection();
        for (Integer t : truckTextures.values()) GLES20.glDeleteTextures(1, new int[] {t}, 0);
        truckTextures.clear();
        truckProgram.delete();
        shadowProgram.delete();
        meshes = new GlMesh[0];
        chunks = new GlMesh[0];
        spheres = new float[0];
        chunkGroup = new int[0];
        order = new int[0];
        dist = new float[0];
        if (skyMesh != null) skyMesh.release();
        skyMesh = null;
        detailData = null;
        if (detailTex != 0) {
            GLES20.glDeleteTextures(1, new int[] {detailTex}, 0);
            detailTex = 0;
        }
        if (texture != 0) {
            GLES20.glDeleteTextures(1, new int[] {texture}, 0);
            texture = 0;
        }
        if (program != 0) {
            GLES20.glDeleteProgram(program);
            program = 0;
        }
        programFailed = false;
        items.clear();
        stats.reset();
    }

    @Override
    public void onSurfaceCreated(GL10 unused, EGLConfig config) {
        // A new context: every GPU object of the old one is gone. Everything is rebuilt lazily.
        program = 0;
        texture = 0;
        detailTex = 0;
        programFailed = false;
        if (skyMesh != null) skyMesh.invalidate();
        for (GlMesh m : meshes) if (m != null) m.invalidate();
        for (GlMesh m : chunks) if (m != null) m.invalidate();
        for (GlMesh m : shadows) if (m != null) m.invalidate();
        truckTextures.clear();
        truckProgram.forget();
        shadowProgram.forget();
        glowProgram.forget();
        for (GlMesh m : beams) if (m != null) m.invalidate();
        roadTex = 0;
        reflFbo = 0;
        reflTex = 0;
        reflDepth = 0;
        reflW = 0;
        reflH = 0;
    }

    @Override
    public void onSurfaceChanged(GL10 unused, int width, int height) {
        surfaceW = width;
        surfaceH = height;
        stats.reset();
    }

    @Override
    public void onDrawFrame(GL10 unused) {
        long t0 = System.nanoTime();
        if (surfaceW <= 0 || surfaceH <= 0) return;
        if (!ensureProgram()) {
            GLES20.glClearColor(0f, 0f, 0f, 1f);
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
            return;
        }
        ensureTexture();
        ensureDetail();
        if (skyMesh != null && !skyMesh.isUploaded()) skyMesh.upload();
        for (GlMesh m : meshes) if (m != null && !m.isUploaded()) m.upload();
        for (GlMesh m : chunks) if (m != null && !m.isUploaded()) m.upload();
        for (GlMesh m : shadows) if (m != null && !m.isUploaded()) m.upload();
        truckProgram.build();
        shadowProgram.build();
        glowProgram.build();
        for (GlMesh m : beams) if (m != null && !m.isUploaded()) m.upload();
        ensureRoad();
        for (GlMesh m : meshes) if (m != null && m.kind == GlMesh.TRUCK) ensureTruckTexture(m.texture);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture);

        int sky, fog, nv;
        float fn, ff, cullDist;
        float sx, sy, sz;
        float wetNow, mistNow;
        float lsr, lsg, lsb, lgr, lgg, lgb, lur, lug, lub;
        RenderList list;
        synchronized (lock) {
            sky = skyRgb;
            fog = fogRgb < 0 ? skyRgb : fogRgb;
            sx = sun[0];
            sy = sun[1];
            sz = sun[2];
            lsr = skyAmb[0]; lsg = skyAmb[1]; lsb = skyAmb[2];
            lgr = groundAmb[0]; lgg = groundAmb[1]; lgb = groundAmb[2];
            lur = sunColor[0]; lug = sunColor[1]; lub = sunColor[2];
            fn = fogNear;
            ff = fogFar;
            cullDist = chunkCull;
            wetNow = wet;
            mistNow = mist;
            nv = viewports;
            for (int v = 0; v < 2; v++) {
                System.arraycopy(camEye[v], 0, snapEye[v], 0, 3);
                System.arraycopy(camTarget[v], 0, snapTarget[v], 0, 3);
                snapFov[v] = camFov[v];
            }
            list = items.acquire();
        }
        float sr = ((sky >> 16) & 0xFF) / 255f, sg = ((sky >> 8) & 0xFF) / 255f, sb = (sky & 0xFF) / 255f;
        float fr = ((fog >> 16) & 0xFF) / 255f, fgr = ((fog >> 8) & 0xFF) / 255f, fb = (fog & 0xFF) / 255f;

        GLES20.glUseProgram(program);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture);
        GLES20.glUniform1i(uTex, 0);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, detailTex);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glUniform1i(uDetail, 1);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE2);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, roadTex);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glUniform1i(uRoad, 2);
        GLES20.glUniform3f(uZenith, sr, sg, sb);
        float seconds = lastFrame == 0L ? 0f : (t0 - lastFrame) * 1e-9f;
        lastFrame = t0;
        RenderToggles tg = toggles;
        boolean skyOff = tg != null && tg.isOff(RenderToggles.SKY);
        boolean detail = detailTex != 0 && !(tg != null && tg.isOff(RenderToggles.DETAIL));
        GLES20.glUniform3f(uSunDir, sx, sy, sz);
        GLES20.glUniform3f(uSkyAmb, lsr, lsg, lsb);
        GLES20.glUniform3f(uGroundAmb, lgr, lgg, lgb);
        GLES20.glUniform3f(uSunColor, lur, lug, lub);
        GLES20.glUniform1f(uUnlit, 0f);
        GLES20.glUniform1f(uDetailOn, 0f);
        GLES20.glUniform3f(uFogColor, fr, fgr, fb);
        GLES20.glUniform1f(uFogNear, fn);
        GLES20.glUniform1f(uFogFar, ff);
        GLES20.glEnable(GLES20.GL_DEPTH_TEST);
        GLES20.glDepthFunc(GLES20.GL_LEQUAL);
        GLES20.glEnable(GLES20.GL_SCISSOR_TEST);
        GLES20.glDisable(GLES20.GL_BLEND);
        GLES20.glCullFace(GLES20.GL_BACK);
        GLES20.glFrontFace(GLES20.GL_CCW);
        cull = -1;

        int tris = 0, draws = 0;
        int count = list.count();

        // planar reflection first (switching off-screen targets in mid-frame is costly on this kind of graphics chip)
        boolean reflect = detail && wetNow > 0f && truckProgram.id != 0 && ensureReflection();
        if (reflect) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, reflFbo);
            GLES20.glClearColor(0f, 0f, 0f, 0f);
            GLES20.glDepthMask(true);
            GLES20.glScissor(0, 0, reflW, reflH);
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT | GLES20.GL_DEPTH_BUFFER_BIT);
            GLES20.glFrontFace(GLES20.GL_CW);      // mirroring turns every triangle round
            // Low and split screen only reflect the closest trucks
            float range = GameView.quality != GameView.LOW && nv == 1 ? 25f : 9f;
            for (int v = 0; v < nv; v++) {
                int vw = surfaceW / nv;
                int vx = v * vw;
                if (v == nv - 1) vw = surfaceW - vx;
                GLES20.glViewport(vx / 2, 0, vw / 2, reflH);
                GLES20.glScissor(vx / 2, 0, vw / 2, reflH);
                float[] eye = snapEye[v];
                Mat4.perspective(proj, snapFov[v], vw / (float) surfaceH, NEAR, FAR);
                Mat4.lookAt(view, eye, snapTarget[v], UP);
                Mat4.multiply(vp, proj, view);
                for (int k = 4; k < 8; k++) vp[k] = -vp[k];   // the world mirrored in the road (y = 0)
                mirrorEye[0] = eye[0];
                mirrorEye[1] = -eye[1];
                mirrorEye[2] = eye[2];
                for (int i = 0; i < count; i++) {
                    if ((list.viewportMask(i) & (1 << v)) == 0) continue;
                    int id = list.meshId(i);
                    if (id < 0 || id >= meshes.length) continue;
                    GlMesh m = meshes[id];
                    if (m == null || !m.isUploaded() || m.kind != GlMesh.TRUCK) continue;
                    System.arraycopy(list.models(), list.modelOffset(i), model, 0, 16);
                    float dx = model[12] - eye[0], dz = model[14] - eye[2];
                    if (dx * dx + dz * dz > range * range) continue;
                    tris += drawTruck(m, list.part(i), list.colorRgb(i), mirrorEye, fn, ff, sx, sy, sz, lsr, lsg, lsb, lgr, lgg,
                            lgb, lur, lug, lub, sr, sg, sb, fr, fgr, fb);
                    draws++;
                }
            }
            GLES20.glFrontFace(GLES20.GL_CCW);
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            GLES20.glUseProgram(program);
        }
        GLES20.glActiveTexture(GLES20.GL_TEXTURE3);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, reflect ? reflTex : roadTex);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glUniform1i(uRefl, 3);
        GLES20.glUniform2f(uInvSize, reflect ? 1f / surfaceW : 0f, reflect ? 1f / surfaceH : 0f);

        for (int v = 0; v < nv; v++) {
            int vw = surfaceW / nv;
            int vx = v * vw;
            if (v == nv - 1) vw = surfaceW - vx;
            GLES20.glViewport(vx, 0, vw, surfaceH);
            GLES20.glScissor(vx, 0, vw, surfaceH);
            GLES20.glDepthMask(true);
            GLES20.glClearColor(sr, sg, sb, 1f);
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT | GLES20.GL_DEPTH_BUFFER_BIT);

            float[] eye = snapEye[v];
            Mat4.perspective(proj, snapFov[v], vw / (float) surfaceH, NEAR, FAR);
            Mat4.lookAt(view, eye, snapTarget[v], UP);
            Mat4.multiply(vp, proj, view);
            frustum.set(vp);
            GLES20.glUniform3f(uEye, eye[0], eye[1], eye[2]);
            // the ground the camera covers in a 1/20 s shutter; a jump (new race, respawn) is not motion
            float mx = 0f, mz = 0f;
            if (seconds > 0f && seconds < 0.2f) {
                float dx0 = eye[0] - lastEye[v][0], dz0 = eye[2] - lastEye[v][2];
                if (dx0 * dx0 + dz0 * dz0 < 16f) {
                    mx = dx0 / seconds * 0.05f;
                    mz = dz0 / seconds * 0.05f;
                    float len = (float) Math.sqrt(mx * mx + mz * mz);
                    if (len > 1.2f) {
                        mx *= 1.2f / len;
                        mz *= 1.2f / len;
                    }
                }
            }
            System.arraycopy(eye, 0, lastEye[v], 0, 3);
            GLES20.glUniform2f(uMotion, detail ? mx : 0f, detail ? mz : 0f);
            GLES20.glUniform1f(uWet, detail ? wetNow : 0f);
            GLES20.glUniform1f(uMist, mistNow);
            // one player on High gets the full road effects; Low and split screen get the light ones
            GLES20.glUniform1f(uRich, GameView.quality != GameView.LOW && nv == 1 ? 1f : 0f);

            // the sky dome: unlit, no fog, no depth, centred on the eye, drawn before everything else
            if (!skyOff && skyMesh != null && skyMesh.isUploaded()) {
                Mat4.translate(model, eye[0], eye[1], eye[2]);
                Mat4.multiply(mvp, vp, model);
                GLES20.glDisable(GLES20.GL_DEPTH_TEST);
                GLES20.glDepthMask(false);
                setCull(false);
                GLES20.glUniform1f(uUnlit, 1f);
                GLES20.glUniform1f(uFogNear, NO_FOG);
                GLES20.glUniform1f(uFogFar, NO_FOG * 2f);
                GLES20.glUniform1f(uFlat, 0f);
                GLES20.glUniform1f(uAlpha, 1f);
                GLES20.glUniformMatrix4fv(uMvp, 1, false, mvp, 0);
                GLES20.glUniformMatrix4fv(uModel, 1, false, model, 0);
                tris += skyMesh.draw(0, aPos, aNormal, aUv);
                draws++;
                GLES20.glUniform1f(uUnlit, 0f);
                GLES20.glUniform1f(uFogNear, fn);
                GLES20.glUniform1f(uFogFar, ff);
                GLES20.glEnable(GLES20.GL_DEPTH_TEST);
                GLES20.glDepthMask(true);
            }

            // static chunks: visible ones, nearest first
            GLES20.glUniform1f(uFlat, 0f);
            GLES20.glUniform1f(uAlpha, 1f);
            int detailNow = detail ? 1 : 0;
            GLES20.glUniform1f(uDetailOn, detailNow);
            GLES20.glUniformMatrix4fv(uModel, 1, false, IDENTITY, 0);
            GLES20.glUniformMatrix4fv(uMvp, 1, false, vp, 0);
            int visible = 0;
            for (int c = 0; c < chunks.length; c++) {
                int s = c * 4;
                if (chunks[c] == null || !chunks[c].isUploaded()) continue;
                if (tg != null && tg.groupOff(chunkGroup[c])) continue;
                if (!frustum.sphereVisible(spheres[s], spheres[s + 1], spheres[s + 2], spheres[s + 3])) continue;
                float dx = spheres[s] - eye[0], dy = spheres[s + 1] - eye[1], dz = spheres[s + 2] - eye[2];
                float d2 = dx * dx + dy * dy + dz * dz;
                if (cullDist > 0f) {
                    float lim = cullDist + spheres[s + 3];
                    if (d2 > lim * lim) continue;
                }
                int j = visible++;
                while (j > 0 && dist[j - 1] > d2) {
                    dist[j] = dist[j - 1];
                    order[j] = order[j - 1];
                    j--;
                }
                dist[j] = d2;
                order[j] = c;
            }
            for (int k = 0; k < visible; k++) {
                GlMesh m = chunks[order[k]];
                setCull(!m.doubleSided());
                tris += m.draw(0, aPos, aNormal, aUv);
                draws++;
            }

            int bit = 1 << v;
            if (shadowProgram.id != 0) {
                int[] n = drawShadows(list, count, bit, eye, fn, ff, cullDist);
                tris += n[0];
                draws += n[1];
                GLES20.glUseProgram(program);
            }

            // dynamic items: opaque first, then the translucent flat ones
            boolean fogOff = false;
            for (int pass = 0; pass < 2; pass++) {
                boolean alphaPass = pass == 1;
                if (alphaPass) {
                    GLES20.glEnable(GLES20.GL_BLEND);
                    GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA);
                    GLES20.glDepthMask(false);
                }
                for (int i = 0; i < count; i++) {
                    if ((list.viewportMask(i) & bit) == 0) continue;
                    int color = list.colorRgb(i);
                    boolean flat = list.flat(i);
                    float alpha = flat ? alphaOf(color) : 1f;
                    if ((alpha < 1f) != alphaPass) continue;
                    int id = list.meshId(i);
                    if (id < 0 || id >= meshes.length) continue;
                    GlMesh m = meshes[id];
                    if (m == null || !m.isUploaded() || m.kind == GlMesh.SHADOW) continue;
                    if (m.kind == GlMesh.TRUCK) {
                        if (truckProgram.id == 0) continue;
                        System.arraycopy(list.models(), list.modelOffset(i), model, 0, 16);
                        tris += drawTruck(m, list.part(i), color, eye, fn, ff, sx, sy, sz, lsr, lsg, lsb, lgr, lgg, lgb,
                                lur, lug, lub, sr, sg, sb, fr, fgr, fb);
                        draws++;
                        continue;
                    }
                    boolean nf = list.noFog(i);
                    if (nf != fogOff) {
                        fogOff = nf;
                        GLES20.glUniform1f(uFogNear, nf ? NO_FOG : fn);
                        GLES20.glUniform1f(uFogFar, nf ? NO_FOG * 2f : ff);
                    }
                    System.arraycopy(list.models(), list.modelOffset(i), model, 0, 16);
                    Mat4.multiply(mvp, vp, model);
                    GLES20.glUniformMatrix4fv(uMvp, 1, false, mvp, 0);
                    GLES20.glUniformMatrix4fv(uModel, 1, false, model, 0);
                    int wantDetail = detail && flat && !alphaPass ? 2 : 0;
                    if (wantDetail != detailNow) {
                        detailNow = wantDetail;
                        GLES20.glUniform1f(uDetailOn, detailNow);
                    }
                    if (flat) {
                        GLES20.glUniform1f(uFlat, 1f);
                        GLES20.glUniform3f(uColor, ((color >> 16) & 0xFF) / 255f, ((color >> 8) & 0xFF) / 255f, (color & 0xFF) / 255f);
                    } else if ((color >>> 24) >= TINT_FLAG && (color >>> 24) <= TINT_FLAG + 3) {   // T-34: repaint only the truck's body colour
                        int ti = (color >>> 24) - TINT_FLAG;
                        GLES20.glUniform1f(uFlat, 2f);
                        GLES20.glUniform3f(uSrc, BODY_SRC[ti][0], BODY_SRC[ti][1], BODY_SRC[ti][2]);
                        GLES20.glUniform3f(uColor, ((color >> 16) & 0xFF) / 255f, ((color >> 8) & 0xFF) / 255f, (color & 0xFF) / 255f);
                    } else {
                        GLES20.glUniform1f(uFlat, 0f);
                    }
                    GLES20.glUniform1f(uAlpha, alpha);
                    setCull(!m.doubleSided());
                    tris += m.draw(list.part(i), aPos, aNormal, aUv);
                    draws++;
                }
            }
            GLES20.glDisable(GLES20.GL_BLEND);
            if (glowProgram.id != 0 && beams.length > 0) {
                int[] n = drawBeams(eye, fn, ff, lur, lug, lub);
                tris += n[0];
                draws += n[1];
                GLES20.glUseProgram(program);
            }
            GLES20.glDepthMask(true);
            GLES20.glUniform1f(uDetailOn, 0f);
            if (fogOff) { // the next viewport draws its static chunks with the normal fog
                GLES20.glUniform1f(uFogNear, fn);
                GLES20.glUniform1f(uFogFar, ff);
            }
        }
        long now = System.nanoTime();
        stats.frameDone(now, now - t0, tris, draws);
    }

    private final int[] shadowCount = new int[2];

    /** The static and the moving soft shadows of one viewport: multiply blending, no depth writes. */
    private int[] drawShadows(RenderList list, int count, int bit, float[] eye, float fn, float ff, float cullDist) {
        ExtraProgram p = shadowProgram;
        shadowCount[0] = 0;
        shadowCount[1] = 0;
        GLES20.glUseProgram(p.id);
        GLES20.glUniform3f(p.uEye, eye[0], eye[1], eye[2]);
        GLES20.glUniform1f(p.uFogNear, fn);
        GLES20.glUniform1f(p.uFogFar, ff);
        GLES20.glEnable(GLES20.GL_BLEND);
        GLES20.glBlendFunc(GLES20.GL_DST_COLOR, GLES20.GL_ZERO);
        GLES20.glDepthMask(false);
        GLES20.glEnable(GLES20.GL_POLYGON_OFFSET_FILL);
        GLES20.glPolygonOffset(-1f, -4f);
        setCull(false);
        GLES20.glUniformMatrix4fv(p.uMvp, 1, false, vp, 0);
        GLES20.glUniformMatrix4fv(p.uModel, 1, false, IDENTITY, 0);
        for (int c = 0; c < shadows.length; c++) {
            int s = c * 4;
            if (shadows[c] == null || !shadows[c].isUploaded()) continue;
            if (!frustum.sphereVisible(shadowSpheres[s], shadowSpheres[s + 1], shadowSpheres[s + 2], shadowSpheres[s + 3])) continue;
            float dx = shadowSpheres[s] - eye[0], dz = shadowSpheres[s + 2] - eye[2];
            float lim = (cullDist > 0f ? Math.min(cullDist, ff) : ff) + shadowSpheres[s + 3];
            if (dx * dx + dz * dz > lim * lim) continue;
            shadowCount[0] += shadows[c].draw(0, aPos, aNormal, aUv);
            shadowCount[1]++;
        }
        for (int i = 0; i < count; i++) {
            if ((list.viewportMask(i) & bit) == 0) continue;
            int id = list.meshId(i);
            if (id < 0 || id >= meshes.length) continue;
            GlMesh m = meshes[id];
            if (m == null || !m.isUploaded() || m.kind != GlMesh.SHADOW) continue;
            System.arraycopy(list.models(), list.modelOffset(i), model, 0, 16);
            Mat4.multiply(mvp, vp, model);
            GLES20.glUniformMatrix4fv(p.uMvp, 1, false, mvp, 0);
            GLES20.glUniformMatrix4fv(p.uModel, 1, false, model, 0);
            shadowCount[0] += m.draw(list.part(i), aPos, aNormal, aUv);
            shadowCount[1]++;
        }
        GLES20.glDisable(GLES20.GL_POLYGON_OFFSET_FILL);
        GLES20.glDisable(GLES20.GL_BLEND);
        GLES20.glDepthMask(true);
        return shadowCount;
    }

    /** The sunbeams of one viewport: light added over the picture, no depth writes. */
    private int[] drawBeams(float[] eye, float fn, float ff, float r, float g, float b) {
        ExtraProgram p = glowProgram;
        shadowCount[0] = 0;
        shadowCount[1] = 0;
        GLES20.glUseProgram(p.id);
        GLES20.glUniform3f(p.uEye, eye[0], eye[1], eye[2]);
        GLES20.glUniform1f(p.uFogNear, fn);
        GLES20.glUniform1f(p.uFogFar, ff);
        GLES20.glUniform3f(p.uSunColor, r, g, b);
        GLES20.glUniformMatrix4fv(p.uMvp, 1, false, vp, 0);
        GLES20.glUniformMatrix4fv(p.uModel, 1, false, IDENTITY, 0);
        GLES20.glEnable(GLES20.GL_BLEND);
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ONE);
        GLES20.glDepthMask(false);
        setCull(false);
        for (int c = 0; c < beams.length; c++) {
            int s = c * 4;
            if (beams[c] == null || !beams[c].isUploaded()) continue;
            if (!frustum.sphereVisible(beamSpheres[s], beamSpheres[s + 1], beamSpheres[s + 2], beamSpheres[s + 3])) continue;
            float dx = beamSpheres[s] - eye[0], dz = beamSpheres[s + 2] - eye[2];
            float lim = ff + beamSpheres[s + 3];
            if (dx * dx + dz * dz > lim * lim) continue;
            shadowCount[0] += beams[c].draw(0, aPos, aNormal, aUv);
            shadowCount[1]++;
        }
        GLES20.glDisable(GLES20.GL_BLEND);
        return shadowCount;
    }

    /** Makes (or remakes after a size change) the reflection picture; false if the chip refuses it. */
    private boolean ensureReflection() {
        int w = surfaceW / 2, h = surfaceH / 2;
        if (reflW == w && reflH == h) return reflFbo != 0;
        releaseReflection();
        reflW = w;
        reflH = h;
        int[] id = new int[1];
        GLES20.glGenTextures(1, id, 0);
        reflTex = id[0];
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, reflTex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture);
        GLES20.glGenRenderbuffers(1, id, 0);
        reflDepth = id[0];
        GLES20.glBindRenderbuffer(GLES20.GL_RENDERBUFFER, reflDepth);
        GLES20.glRenderbufferStorage(GLES20.GL_RENDERBUFFER, GLES20.GL_DEPTH_COMPONENT16, w, h);
        GLES20.glGenFramebuffers(1, id, 0);
        reflFbo = id[0];
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, reflFbo);
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, reflTex, 0);
        GLES20.glFramebufferRenderbuffer(GLES20.GL_FRAMEBUFFER, GLES20.GL_DEPTH_ATTACHMENT, GLES20.GL_RENDERBUFFER, reflDepth);
        boolean ok = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) == GLES20.GL_FRAMEBUFFER_COMPLETE;
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        if (!ok) {
            Log.e(TAG, "No reflection picture on this graphics chip");
            releaseReflection();
            reflW = w;
            reflH = h;
        }
        return ok;
    }

    private void releaseReflection() {
        if (reflFbo != 0) GLES20.glDeleteFramebuffers(1, new int[] {reflFbo}, 0);
        if (reflTex != 0) GLES20.glDeleteTextures(1, new int[] {reflTex}, 0);
        if (reflDepth != 0) GLES20.glDeleteRenderbuffers(1, new int[] {reflDepth}, 0);
        reflFbo = 0;
        reflTex = 0;
        reflDepth = 0;
        reflW = 0;
        reflH = 0;
    }

    /** The road surface picture on the graphics chip: repeating, with mipmaps. */
    private void ensureRoad() {
        if (roadTex != 0) return;
        byte[] rgba = RoadSurface.rgba();
        java.nio.ByteBuffer px = java.nio.ByteBuffer.allocateDirect(rgba.length);
        px.put(rgba).position(0);
        int[] t = new int[1];
        GLES20.glGenTextures(1, t, 0);
        roadTex = t[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, roadTex);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR_MIPMAP_NEAREST);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, RoadSurface.SIZE, RoadSurface.SIZE, 0, GLES20.GL_RGBA,
                GLES20.GL_UNSIGNED_BYTE, px);
        GLES20.glGenerateMipmap(GLES20.GL_TEXTURE_2D);
    }

    /** One part of a textured truck ({@code model} already set); switches to the truck program and back. */
    private int drawTruck(GlMesh m, int part, int color, float[] eye, float fn, float ff, float sx, float sy, float sz,
            float lsr, float lsg, float lsb, float lgr, float lgg, float lgb, float lur, float lug, float lub,
            float zr, float zg, float zb, float fr, float fg, float fb) {
        Integer tex = truckTextures.get(m.texture);
        if (tex == null) return 0;
        ExtraProgram p = truckProgram;
        GLES20.glUseProgram(p.id);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex);
        GLES20.glUniform1i(p.uTex, 0);
        GLES20.glUniform3f(p.uEye, eye[0], eye[1], eye[2]);
        GLES20.glUniform1f(p.uFogNear, fn);
        GLES20.glUniform1f(p.uFogFar, ff);
        GLES20.glUniform3f(p.uSunDir, sx, sy, sz);
        GLES20.glUniform3f(p.uSunColor, lur, lug, lub);
        GLES20.glUniform3f(p.uSkyAmb, lsr, lsg, lsb);
        GLES20.glUniform3f(p.uGroundAmb, lgr, lgg, lgb);
        GLES20.glUniform3f(p.uZenith, zr, zg, zb);
        GLES20.glUniform3f(p.uFogColor, fr, fg, fb);
        boolean painted = (color >>> 24) != 0;
        GLES20.glUniform4f(p.uPaint, ((color >> 16) & 0xFF) / 255f, ((color >> 8) & 0xFF) / 255f, (color & 0xFF) / 255f,
                painted ? 1f : 0f);
        GLES20.glUniform1f(p.uRef, m.paintRef);
        Mat4.multiply(mvp, vp, model);
        GLES20.glUniformMatrix4fv(p.uMvp, 1, false, mvp, 0);
        GLES20.glUniformMatrix4fv(p.uModel, 1, false, model, 0);
        setCull(!m.doubleSided());
        int tris = m.draw(part, aPos, aNormal, aUv);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture);
        GLES20.glUseProgram(program);
        return tris;
    }

    /**
     * A truck texture with mipmaps. The bytes are uploaded as they are (not premultiplied), because the alpha is a
     * material mask and must not change the colours.
     */
    private void ensureTruckTexture(String path) {
        if (path == null || truckTextures.containsKey(path)) return;
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inScaled = false;
        o.inPreferredConfig = Bitmap.Config.ARGB_8888;
        o.inPremultiplied = false;
        try (InputStream in = context.getAssets().open(path)) {
            Bitmap b = BitmapFactory.decodeStream(in, null, o);
            if (b == null) {
                Log.e(TAG, path + " could not be decoded");
                return;
            }
            java.nio.ByteBuffer px = java.nio.ByteBuffer.allocateDirect(b.getByteCount());
            b.copyPixelsToBuffer(px);
            px.position(0);
            int[] t = new int[1];
            GLES20.glGenTextures(1, t, 0);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, t[0]);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR_MIPMAP_NEAREST);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, b.getWidth(), b.getHeight(), 0, GLES20.GL_RGBA,
                    GLES20.GL_UNSIGNED_BYTE, px);
            GLES20.glGenerateMipmap(GLES20.GL_TEXTURE_2D);
            truckTextures.put(path, t[0]);
            b.recycle();
        } catch (IOException e) {
            Log.e(TAG, path + " could not be read: " + e.getMessage());
        }
    }

    /** A second shader program with the same attribute slots as the main one (so the enabled arrays are shared). */
    private final class ExtraProgram {
        private final String vertex, fragment;
        int id, uMvp, uModel, uEye, uFogNear, uFogFar, uTex, uSunDir, uSunColor, uSkyAmb, uGroundAmb, uZenith, uFogColor,
                uPaint, uRef;
        private boolean failed;

        ExtraProgram(String vertex, String fragment) {
            this.vertex = vertex;
            this.fragment = fragment;
        }

        void build() {
            if (id != 0 || failed) return;
            int vs = compile(GLES20.GL_VERTEX_SHADER, vertex);
            int fs = compile(GLES20.GL_FRAGMENT_SHADER, fragment);
            if (vs == 0 || fs == 0) {
                failed = true;
                return;
            }
            int p = GLES20.glCreateProgram();
            GLES20.glAttachShader(p, vs);
            GLES20.glAttachShader(p, fs);
            GLES20.glBindAttribLocation(p, aPos, "aPos");
            GLES20.glBindAttribLocation(p, aNormal, "aNormal");
            GLES20.glBindAttribLocation(p, aUv, "aUv");
            GLES20.glLinkProgram(p);
            int[] ok = new int[1];
            GLES20.glGetProgramiv(p, GLES20.GL_LINK_STATUS, ok, 0);
            GLES20.glDeleteShader(vs);
            GLES20.glDeleteShader(fs);
            if (ok[0] == 0) {
                Log.e(TAG, "Shader link failed: " + GLES20.glGetProgramInfoLog(p));
                GLES20.glDeleteProgram(p);
                failed = true;
                return;
            }
            id = p;
            uMvp = GLES20.glGetUniformLocation(p, "uMvp");
            uModel = GLES20.glGetUniformLocation(p, "uModel");
            uEye = GLES20.glGetUniformLocation(p, "uEye");
            uFogNear = GLES20.glGetUniformLocation(p, "uFogNear");
            uFogFar = GLES20.glGetUniformLocation(p, "uFogFar");
            uTex = GLES20.glGetUniformLocation(p, "uTex");
            uSunDir = GLES20.glGetUniformLocation(p, "uSunDir");
            uSunColor = GLES20.glGetUniformLocation(p, "uSunColor");
            uSkyAmb = GLES20.glGetUniformLocation(p, "uSkyAmb");
            uGroundAmb = GLES20.glGetUniformLocation(p, "uGroundAmb");
            uZenith = GLES20.glGetUniformLocation(p, "uZenith");
            uFogColor = GLES20.glGetUniformLocation(p, "uFogColor");
            uPaint = GLES20.glGetUniformLocation(p, "uPaint");
            uRef = GLES20.glGetUniformLocation(p, "uRef");
        }

        void forget() {
            id = 0;
            failed = false;
        }

        void delete() {
            if (id != 0) GLES20.glDeleteProgram(id);
            forget();
        }
    }

    private void setCull(boolean on) {
        int want = on ? 1 : 0;
        if (cull == want) return;
        cull = want;
        if (on) GLES20.glEnable(GLES20.GL_CULL_FACE);
        else GLES20.glDisable(GLES20.GL_CULL_FACE);
    }

    private boolean ensureProgram() {
        if (program != 0) return true;
        if (programFailed) return false;
        int vs = compile(GLES20.GL_VERTEX_SHADER, Shaders.VERTEX);
        int fs = compile(GLES20.GL_FRAGMENT_SHADER, Shaders.FRAGMENT);
        if (vs == 0 || fs == 0) {
            programFailed = true;
            return false;
        }
        int p = GLES20.glCreateProgram();
        GLES20.glAttachShader(p, vs);
        GLES20.glAttachShader(p, fs);
        GLES20.glLinkProgram(p);
        int[] ok = new int[1];
        GLES20.glGetProgramiv(p, GLES20.GL_LINK_STATUS, ok, 0);
        GLES20.glDeleteShader(vs);
        GLES20.glDeleteShader(fs);
        if (ok[0] == 0) {
            Log.e(TAG, "Shader link failed: " + GLES20.glGetProgramInfoLog(p));
            GLES20.glDeleteProgram(p);
            programFailed = true;
            return false;
        }
        program = p;
        aPos = GLES20.glGetAttribLocation(p, "aPos");
        aNormal = GLES20.glGetAttribLocation(p, "aNormal");
        aUv = GLES20.glGetAttribLocation(p, "aUv");
        uMvp = GLES20.glGetUniformLocation(p, "uMvp");
        uModel = GLES20.glGetUniformLocation(p, "uModel");
        uSunDir = GLES20.glGetUniformLocation(p, "uSunDir");
        uEye = GLES20.glGetUniformLocation(p, "uEye");
        uFogNear = GLES20.glGetUniformLocation(p, "uFogNear");
        uFogFar = GLES20.glGetUniformLocation(p, "uFogFar");
        uTex = GLES20.glGetUniformLocation(p, "uTex");
        uFlat = GLES20.glGetUniformLocation(p, "uFlat");
        uColor = GLES20.glGetUniformLocation(p, "uColor");
        uSrc = GLES20.glGetUniformLocation(p, "uSrc");
        uFogColor = GLES20.glGetUniformLocation(p, "uFogColor");
        uAlpha = GLES20.glGetUniformLocation(p, "uAlpha");
        uSkyAmb = GLES20.glGetUniformLocation(p, "uSkyAmb");
        uGroundAmb = GLES20.glGetUniformLocation(p, "uGroundAmb");
        uSunColor = GLES20.glGetUniformLocation(p, "uSunColor");
        uUnlit = GLES20.glGetUniformLocation(p, "uUnlit");
        uDetailOn = GLES20.glGetUniformLocation(p, "uDetailOn");
        uDetail = GLES20.glGetUniformLocation(p, "uDetail");
        uRoad = GLES20.glGetUniformLocation(p, "uRoad");
        uZenith = GLES20.glGetUniformLocation(p, "uZenith");
        uWet = GLES20.glGetUniformLocation(p, "uWet");
        uMist = GLES20.glGetUniformLocation(p, "uMist");
        uMotion = GLES20.glGetUniformLocation(p, "uMotion");
        uRich = GLES20.glGetUniformLocation(p, "uRich");
        uRefl = GLES20.glGetUniformLocation(p, "uRefl");
        uInvSize = GLES20.glGetUniformLocation(p, "uInvSize");
        GLES20.glUseProgram(p);
        GLES20.glEnableVertexAttribArray(aPos);
        GLES20.glEnableVertexAttribArray(aNormal);
        GLES20.glEnableVertexAttribArray(aUv);
        return true;
    }

    private static int compile(int type, String source) {
        int s = GLES20.glCreateShader(type);
        GLES20.glShaderSource(s, source);
        GLES20.glCompileShader(s);
        int[] ok = new int[1];
        GLES20.glGetShaderiv(s, GLES20.GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) {
            Log.e(TAG, "Shader compile failed: " + GLES20.glGetShaderInfoLog(s));
            GLES20.glDeleteShader(s);
            return 0;
        }
        return s;
    }

    /** The palette atlas: nearest filtering, no mipmaps, clamped. Uploaded once. */
    private void ensureTexture() {
        if (texture != 0) return;
        int[] t = new int[1];
        GLES20.glGenTextures(1, t, 0);
        texture = t[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_NEAREST);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        BitmapFactory.Options o = new BitmapFactory.Options();
        o.inScaled = false;
        o.inPreferredConfig = Bitmap.Config.ARGB_8888;
        o.inMutable = palette != null;
        try (InputStream in = context.getAssets().open("art/race/colormap.png")) {
            Bitmap b = BitmapFactory.decodeStream(in, null, o);
            if (b != null) {
                if (palette != null && b.getWidth() == PaletteSwatches.SIZE && b.getHeight() == PaletteSwatches.SIZE) {
                    int[] px = new int[PaletteSwatches.SIZE * PaletteSwatches.SIZE];
                    b.getPixels(px, 0, PaletteSwatches.SIZE, 0, 0, PaletteSwatches.SIZE, PaletteSwatches.SIZE);
                    palette.paintInto(px);
                    b.setPixels(px, 0, PaletteSwatches.SIZE, 0, 0, PaletteSwatches.SIZE, PaletteSwatches.SIZE);
                }
                GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, b, 0);
                b.recycle();
            } else {
                Log.e(TAG, "colormap.png could not be decoded");
            }
        } catch (IOException e) {
            Log.e(TAG, "colormap.png could not be read: " + e.getMessage());
        }
    }

    /** The detail atlas: 512x512 luminance with mipmaps, trilinear. Uploaded when set; texture unit 1. */
    private void ensureDetail() {
        if (detailTex != 0 || detailData == null) return;
        int n = DetailTexture.ATLAS;
        if (detailData.length != n * n) return;
        int[] t = new int[1];
        GLES20.glGenTextures(1, t, 0);
        detailTex = t[0];
        GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, detailTex);
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
        java.nio.ByteBuffer bb = java.nio.ByteBuffer.allocateDirect(detailData.length);
        bb.put(detailData).position(0);
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE, n, n, 0, GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, bb);
        GLES20.glGenerateMipmap(GLES20.GL_TEXTURE_2D);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR_MIPMAP_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
    }
}
