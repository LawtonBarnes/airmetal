/* Floyd-Steinberg error diffusion for dither.py, serpentine scan.
 * Built once per Pi by dither.py (cc -O2 -shared) and loaded via ctypes:
 * error diffusion is a strictly serial loop, which numpy can't do fast.
 *
 * rgb:  h*w*3 bytes, row-major
 * lut:  65536 entries, RGB565 index -> palette index
 * pal:  n*3 floats, the palette colors
 * out:  h*w palette indices
 * buf:  scratch, 2*(w+2)*3 floats
 * strength: share of the error passed on (1 = classic Floyd-Steinberg)
 */
#include <stdint.h>
#include <string.h>

void fs_dither(const uint8_t *rgb, int w, int h, const uint16_t *lut, const float *pal,
               float strength, uint16_t *out, float *buf)
{
    size_t row = (size_t)(w + 2) * 3;
    float *cur = buf, *nxt = buf + row;
    memset(buf, 0, sizeof(float) * row * 2);
    for (int y = 0; y < h; y++) {
        int dx = (y & 1) ? -1 : 1;
        int x = (y & 1) ? w - 1 : 0;
        memset(nxt, 0, sizeof(float) * row);
        for (int i = 0; i < w; i++, x += dx) {
            const uint8_t *p = rgb + ((size_t)y * w + x) * 3;
            float *e = cur + (size_t)(x + 1) * 3;
            float v[3];
            int q[3];
            for (int c = 0; c < 3; c++) {
                float t = p[c] + e[c];
                t = t < 0.f ? 0.f : (t > 255.f ? 255.f : t);
                v[c] = t;
                q[c] = (int)t;
            }
            uint16_t k = lut[((q[0] >> 3) << 11) | ((q[1] >> 2) << 5) | (q[2] >> 3)];
            out[(size_t)y * w + x] = k;
            const float *pc = pal + (size_t)k * 3;
            for (int c = 0; c < 3; c++) {
                float err = (v[c] - pc[c]) * strength;
                cur[(size_t)(x + 1 + dx) * 3 + c] += err * (7.f / 16.f);
                nxt[(size_t)(x + 1 - dx) * 3 + c] += err * (3.f / 16.f);
                nxt[(size_t)(x + 1) * 3 + c] += err * (5.f / 16.f);
                nxt[(size_t)(x + 1 + dx) * 3 + c] += err * (1.f / 16.f);
            }
        }
        float *t = cur;
        cur = nxt;
        nxt = t;
    }
}
