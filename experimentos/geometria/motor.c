/* Empaque sin fisica sobre el mapa de alturas de IR-BPP (32x32 de 1 cm, caja de 30 cm, acciones cada 2 cm), igual para
   todos los conjuntos. Un objeto a la vista. La decision es una suma de medidas x pesos; los pesos se aprenden (CEM).
   gcc -O3 -march=native -ffast-math -fopenmp motor.c -o motor -lm
   motor DATOS probar DESDE HASTA HILOS [pesos...]      motor DATOS aprender VUELTAS CAJAS HILOS SEMILLA [pesos iniciales] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <omp.h>
#define C 32
#define ALTO 30.0f
#define NF 13
static const char *NOM[NF] = {"apoyo", "tope", "hueco_tapado", "sube_mapa", "contacto_abajo", "pared", "contacto_lado", "desnivel", "desnivel2", "esquina", "hueco_x_llena", "tope_x_llena", "borde_libre"};
typedef struct { int nx, ny; float ez, *T, *B, *mT, *mB; } S;
static S sh[4000][8]; static int grupo[4000], ns, nr, ng, *lg[2000], nl[2000], nq, (*sec)[100], *lq; static float pg[2000], vol[4000];
typedef struct { uint64_t s; } R;
static inline uint32_t rnd(R *r) { r->s ^= r->s << 13; r->s ^= r->s >> 7; r->s ^= r->s << 17; return r->s >> 32; }
static inline float uni(R *r) { return rnd(r) * 2.3283064e-10f; }
static float gauss(R *r) { return sqrtf(-2 * logf(uni(r) + 1e-12f)) * cosf(6.2831853f * uni(r)); }
static int sorteo(R *r) { float u = uni(r); int g = 0; while (g < ng - 1 && u >= pg[g]) u -= pg[g++]; return lg[g][rnd(r) % nl[g]]; }
#define RD(p, n) if (fread(p, 4, n, f) != (size_t)(n)) { puts("archivo malo"); exit(1); }
static void leer(const char *a) {
  FILE *f = fopen(a, "rb"); if (!f) exit(1); int h[3]; RD(h, 3); ns = h[0]; nr = h[1]; ng = h[2];
  for (int k = 0; k < ns; k++) { float v[2]; RD(grupo + k, 1); RD(v, 2); pg[grupo[k]] = v[0]; vol[k] = v[1];
    for (int r = 0; r < nr; r++) { S *s = &sh[k][r]; int d[2]; RD(d, 2); s->nx = d[0]; s->ny = d[1]; RD(&s->ez, 1); int n = d[0] * d[1]; float *m = malloc(16 * n); RD(m, 4 * n); s->T = m; s->B = m + n; s->mT = m + 2 * n; s->mB = m + 3 * n; } }
  for (int g = 0; g < ng; g++) { for (int k = 0; k < ns; k++) nl[g] += grupo[k] == g; lg[g] = malloc(4 * nl[g]); int i = 0; for (int k = 0; k < ns; k++) if (grupo[k] == g) lg[g][i++] = k; }
  RD(&nq, 1); sec = calloc(nq, sizeof *sec); lq = malloc(4 * nq); for (int q = 0; q < nq; q++) { RD(lq + q, 1); RD(sec[q], lq[q]); } fclose(f);
}
static inline float altura(const float *h, const S *s, int X, int Y) {
  float z = 0; for (int i = 0; i < s->nx; i++) { const float *a = h + (X + i) * C + Y, *b = s->B + i * s->ny, *m = s->mB + i * s->ny; for (int j = 0; j < s->ny; j++) { float w = (a[j] - b[j]) * m[j]; z = w > z ? w : z; } } return z;
}
static void medir(const float *h, const S *s, int X, int Y, float z, float lleno, float *f) {
  float g[(C + 2) * (C + 2)]; int nx = s->nx, ny = s->ny, w = ny + 2; float hueco = 0, sube = 0, toca = 0, celdas = 0;
  for (int i = -1; i <= nx; i++) for (int j = -1; j <= ny; j++) { int x = X + i, y = Y + j; g[(i + 1) * w + j + 1] = x < 0 || y < 0 || x >= C || y >= C ? -1 : h[x * C + y]; }
  float lado = 0, per = 0, pared = 0, libre = 0;
  for (int i = 0; i < nx; i++) for (int j = 0; j < ny; j++) { int q = i * ny + j; float o = h[(X + i) * C + Y + j];
    if (s->mB[q] > 0) { float d = z + s->B[q] - o; hueco += d; toca += d < 0.5f; celdas++; }
    if (s->mT[q] > 0) { float t = z + s->T[q]; if (t > o) { sube += t - o; g[(i + 1) * w + j + 1] = t; } } }
  float antes = 0, desp = 0, antes2 = 0, desp2 = 0;
#define PAR(a, b, x1, y1, x2, y2) { float p = g[a], q = g[b]; if (p >= 0 && q >= 0) { float d = fabsf(p - q); desp += d; desp2 += d * d; d = fabsf(h[(x1) * C + (y1)] - h[(x2) * C + (y2)]); antes += d; antes2 += d * d; } }
  for (int i = 0; i <= nx; i++) for (int j = 0; j <= ny; j++) { int a = i * w + j, x = X + i - 1, y = Y + j - 1; if (j > 0) PAR(a, a + w, x, y, x + 1, y) if (i > 0) PAR(a, a + 1, x, y, x, y + 1) }
  float medio = z + s->ez * 0.5f;
  for (int j = 1; j <= ny; j++) { float p = g[j], q = g[(nx + 1) * w + j]; per += 2; pared += (p < 0) + (q < 0); lado += (p >= medio) + (q >= medio); }
  for (int i = 1; i <= nx; i++) { float p = g[i * w], q = g[i * w + ny + 1]; per += 2; pared += (p < 0) + (q < 0); lado += (p >= medio) + (q >= medio); }
  libre = per - pared - lado; float top = z + s->ez;
  f[0] = z / ALTO; f[1] = top / ALTO; f[2] = hueco / 1000; f[3] = sube / 1000; f[4] = celdas > 0 ? toca / celdas : 0; f[5] = pared / per; f[6] = lado / per;
  f[7] = (desp - antes) / 1000; f[8] = (desp2 - antes2) / 10000; f[9] = (float)((X < C - X - nx ? X : C - X - nx) + (Y < C - Y - ny ? Y : C - Y - ny)) / C; f[10] = f[2] * lleno; f[11] = f[1] * f[1]; f[12] = libre / 100;
}
static int elegir(const float *h, int k, const float *w, float lleno, int *mr, int *mx, int *my, float *mz) {
  float best = -1e30f; int ok = 0;
  for (int r = 0; r < nr; r++) { const S *s = &sh[k][r]; int ax = (s->nx + 1) / 2, ay = (s->ny + 1) / 2;
    for (int x = 0; x + ax <= C / 2; x++) for (int y = 0; y + ay <= C / 2; y++) { if (2 * x + s->nx > C || 2 * y + s->ny > C) continue;
      float z = altura(h, s, 2 * x, 2 * y); if (z + s->ez > ALTO + 1e-4f) continue;
      float f[NF], v = 0; medir(h, s, 2 * x, 2 * y, z, lleno, f); for (int i = 0; i < NF; i++) v += w[i] * f[i];
      if (v > best) { best = v; *mr = r; *mx = 2 * x; *my = 2 * y; *mz = z; ok = 1; } } }
  return ok;
}
static void poner(float *h, const S *s, int X, int Y, float z) { for (int i = 0; i < s->nx; i++) for (int j = 0; j < s->ny; j++) { int q = i * s->ny + j; if (s->mT[q] > 0) { float t = z + s->T[q], *o = h + (X + i) * C + Y + j; if (t > *o) *o = t; } } }
static float caja(const float *w, const int *lista, int n, R *rg, int *obj) {
  float h[C * C] = {0}, u = 0; int i = 0; for (;; i++) { if (lista && i >= n) break; int k = lista ? lista[i] : sorteo(rg), r, x, y; float z; if (!elegir(h, k, w, u, &r, &x, &y, &z)) break; poner(h, &sh[k][r], x, y, z); u += vol[k]; } if (obj) *obj += i; return u;
}
static void probar(const float *w, int d, int e, const char *t) {
  double s = 0, s2 = 0, o = 0, t0 = omp_get_wtime();
  #pragma omp parallel for schedule(dynamic) reduction(+:s,s2,o)
  for (int q = d; q <= e; q++) { int n = 0; float u = 100 * caja(w, sec[q], lq[q], 0, &n); s += u; s2 += u * u; o += n; }
  int n = e - d + 1; double m = s / n; printf("%-22s %d cajas: %.2f +- %.2f %%, %.1f objetos, %.4f s/caja\n", t, n, m, sqrt((s2 / n - m * m) / (n - 1)), o / n, (omp_get_wtime() - t0) / n); fflush(stdout);
}
static int cmp(const void *a, const void *b) { float x = *(float *)a, y = *(float *)b; return x < y ? 1 : x > y ? -1 : 0; }
/* Para Python (a5/geometry.py): h en cm; salida: giro, x, y (celdas de 1 cm), z. */
void cargar(const char *a) { leer(a); }
int decidir(const float *h, int k, const float *w, float lleno, float *out) { int r, x, y; float z; if (!elegir(h, k, w, lleno, &r, &x, &y, &z)) return 0; out[0] = r; out[1] = x; out[2] = y; out[3] = z; return 1; }
void medidas(const float *h, int k, int r, int x, int y, float lleno, float *f) { const S *s = &sh[k][r]; medir(h, s, x, y, altura(h, s, x, y), lleno, f); }
/* Diagnostico: cuanto se hunde el objeto (cm) = altura maxima del mapa bajo su huella - altura de su base. */
void hundido_lote(const float *h, int k, int n, const int *rxy, float *out) {
  for (int i = 0; i < n; i++) { int r = rxy[3 * i], X = rxy[3 * i + 1], Y = rxy[3 * i + 2]; const S *s = &sh[k][r]; out[i] = -1;
    if (r < 0 || r >= nr || X < 0 || Y < 0 || X + s->nx > C || Y + s->ny > C) continue;
    float z = altura(h, s, X, Y), m = 0;
    for (int a = 0; a < s->nx; a++) for (int b = 0; b < s->ny; b++) if (s->mB[a * s->ny + b] > 0) { float o = h[(X + a) * C + Y + b]; if (o > m) m = o; }
    out[i] = m - z; } }
/* Para a5/geoq.py: medidas de n lugares (giro, x, y en celdas de 1 cm) en f[n*13]; -1 en ok si el objeto no cabe ahi. */
void medidas_lote(const float *h, int k, int n, const int *rxy, float lleno, float *f, int *ok) {
  for (int i = 0; i < n; i++) { int r = rxy[3 * i], x = rxy[3 * i + 1], y = rxy[3 * i + 2]; const S *s = &sh[k][r];
    ok[i] = r >= 0 && r < nr && x >= 0 && y >= 0 && x + s->nx <= C && y + s->ny <= C;
    if (ok[i]) medir(h, s, x, y, altura(h, s, x, y), lleno, f + NF * i); else memset(f + NF * i, 0, NF * sizeof(float)); } }
int main(int c, char **v) {
  leer(v[1]); if (!strcmp(v[2], "probar")) { int d = atoi(v[3]), e = atoi(v[4]); omp_set_num_threads(atoi(v[5]));
    if (c > 6) { float w[NF] = {0}; for (int i = 0; i < NF && i + 6 < c; i++) w[i] = atof(v[i + 6]); probar(w, d, e, "pesos dados"); return 0; }
    float bl[NF] = {-100, 0, 0, 0, 0, 0, 0, 0, 0, -1}, hm[NF] = {0, 0, 0, -100, 0, 0, 0, 0, 0, -1}; probar(bl, d, e, "mas abajo y esquina"); probar(hm, d, e, "HM"); return 0; }
  int vueltas = atoi(v[3]), M = atoi(v[4]); omp_set_num_threads(atoi(v[5])); int sem = atoi(v[6]); enum { P = 48, EL = 8 }; float mu[NF] = {-1, -1, -1, -1, 1, 1, 1, -1, -1, 0, 0, 0, 0}, sd[NF]; for (int i = 0; i < NF; i++) { sd[i] = 1; if (c > 7 + i) { mu[i] = atof(v[7 + i]); sd[i] = 0.3; } }
  R g = {sem * 0x9E3779B97F4A7C15ull + 7}; for (int i = 0; i < 20; i++) rnd(&g); double t0 = omp_get_wtime();
  for (int it = 0; it < vueltas; it++) { float x[P][NF + 1]; for (int p = 0; p < P; p++) { x[p][0] = 0; for (int i = 0; i < NF; i++) x[p][i + 1] = p ? mu[i] + sd[i] * gauss(&g) : mu[i]; }
    uint64_t base = ((uint64_t)rnd(&g) << 20) + 1;
    #pragma omp parallel for schedule(dynamic) collapse(2)
    for (int b = 0; b < M; b++) for (int p = 0; p < P; p++) { R r = {(base + b) * 0x9E3779B97F4A7C15ull}; for (int i = 0; i < 10; i++) rnd(&r); float u = caja(x[p] + 1, 0, 0, &r, 0);
      #pragma omp atomic
      x[p][0] += u / M; }
    float centro = x[0][0]; qsort(x, P, sizeof x[0], cmp); float ruido = 0.2f * (1 - (float)it / vueltas);
    for (int i = 0; i < NF; i++) { float m = 0, s = 0; for (int p = 0; p < EL; p++) m += x[p][i + 1] / EL; for (int p = 0; p < EL; p++) s += (x[p][i + 1] - m) * (x[p][i + 1] - m) / EL; mu[i] = m; sd[i] = sqrtf(s) + ruido; }
    float e = 0; for (int i = 0; i < NF; i++) e += mu[i] * mu[i]; e = sqrtf(e / NF); for (int i = 0; i < NF; i++) { mu[i] /= e; sd[i] /= e; }
    if (it % 5 == 4 || it == vueltas - 1) { printf("vuelta %d: centro %.2f, mejor %.2f, %.0f s\n", it + 1, 100 * centro, 100 * x[0][0], omp_get_wtime() - t0); printf("PESOS"); for (int i = 0; i < NF; i++) printf(" %.4f", mu[i]); puts(""); fflush(stdout); } }
  printf("PESOS"); for (int i = 0; i < NF; i++) printf(" %.4f", mu[i]); puts(""); for (int i = 0; i < NF; i++) printf("  %s %.2f\n", NOM[i], mu[i]);
  probar(mu, 1001, 3000, "aprendido");
}
