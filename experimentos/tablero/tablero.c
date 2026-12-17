/* BlockOut como tablero 5x5 de alturas 0-5 (cubos de 6 cm), sin fisica: para probar rapido formas de decidir.
   Un solo objeto a la vista: la busqueda inventa futuros con el sorteo de entrenamiento, nunca mira la secuencia.
   gcc -O3 -march=native -fopenmp tablero.c -o tablero -lm ; ./tablero datos.txt modo desde hasta [futuros] [hilos] [archivo]
   modo 0-3: reglas; 10: aprender «desde» millones de cajas y guardar; 11: evaluar lo aprendido */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
#define N 5
typedef struct { int nx, ny, n, g; signed char x[8], y[8], b[8], t[8]; float v; int vol; } P; /* columnas: base y tope */
static P pz[64][4]; static int np, ng, gl[32][32], gn[32], ns, *sec[10001], sl[10001];
typedef struct { uint64_t s; } R;
static inline uint32_t rnd(R *r) { r->s ^= r->s << 13; r->s ^= r->s >> 7; r->s ^= r->s << 17; return r->s >> 32; }
static inline int sorteo(R *r) { int g = rnd(r) % ng; return gl[g][rnd(r) % gn[g]]; }
static void leer(const char *f) {
  FILE *h = fopen(f, "r"); if (!h || fscanf(h, "%d %d", &np, &ng) != 2) exit(1);
  for (int k = 0; k < np; k++) {
    int g, d[3], c[3][3][3] = {0}; float v; if (fscanf(h, "%d %d %d %d %f", &g, d, d + 1, d + 2, &v) != 5) exit(1);
    for (int i = 0; i < d[0]; i++) for (int j = 0; j < d[1]; j++) for (int l = 0; l < d[2]; l++) if (fscanf(h, "%d", &c[i][j][l]) != 1) exit(1);
    gl[g][gn[g]++] = k;
    for (int r = 0; r < 4; r++) {
      P *p = &pz[k][r]; p->n = 0; p->vol = 0; p->v = v; p->g = g; p->nx = r % 2 ? d[1] : d[0]; p->ny = r % 2 ? d[0] : d[1];
      for (int i = 0; i < p->nx; i++) for (int j = 0; j < p->ny; j++) {
        int a = r == 0 ? i : r == 1 ? j : r == 2 ? d[0]-1-i : d[0]-1-j, b = r == 0 ? j : r == 1 ? d[1]-1-i : r == 2 ? d[1]-1-j : i, lo = 9, hi = -1;
        for (int l = 0; l < d[2]; l++) if (c[a][b][l]) { if (l < lo) lo = l; hi = l + 1; p->vol++; }
        if (hi > 0) { int q = p->n++; p->x[q] = i; p->y[q] = j; p->b[q] = lo; p->t[q] = hi; }
      }
    }
  }
  if (fscanf(h, "%d", &ns) != 1) exit(1);
  for (int s = 0; s < ns; s++) { if (fscanf(h, "%d", sl + s) != 1) exit(1); sec[s] = malloc(4 * sl[s]); for (int i = 0; i < sl[s]; i++) if (fscanf(h, "%d", sec[s] + i) != 1) exit(1); }
}
typedef struct { int r, x, y, z; float costo; } A;
static inline int cabe(const signed char *h, const P *p, int x, int y) {
  int z = 0; for (int q = 0; q < p->n; q++) { int w = h[(x + p->x[q]) * N + y + p->y[q]] - p->b[q]; if (w > z) z = w; }
  for (int q = 0; q < p->n; q++) if (z + p->t[q] > N) return -1;
  return z;
}
static inline void poner(signed char *h, const P *p, int x, int y, int z) { for (int q = 0; q < p->n; q++) h[(x + p->x[q]) * N + y + p->y[q]] = z + p->t[q]; }
/* regla 0: mas abajo, luego esquina (DBLF). 1: menor aumento del mapa (HM). 2: huecos tapados + perimetro expuesto. 3: al azar */
static int lugares(const signed char *h, int k, A *a) {
  int n = 0;
  for (int r = 0; r < 4; r++) { const P *p = &pz[k][r];
    for (int x = 0; x + p->nx <= N; x++) for (int y = 0; y + p->ny <= N; y++) { int z = cabe(h, p, x, y); if (z >= 0) a[n++] = (A){r, x, y, z, 0}; } }
  return n;
}
static float costo(const signed char *h, int k, const A *a, int regla, R *rg) {
  const P *p = &pz[k][a->r];
  if (regla == 3) return rnd(rg) % 100000;
  if (regla == 0) return a->z * 100 + a->x + a->y;
  int suma = 0, hueco = 0; for (int q = 0; q < p->n; q++) { int w = h[(a->x + p->x[q]) * N + a->y + p->y[q]]; suma += a->z + p->t[q] - w; hueco += a->z + p->b[q] - w; }
  if (regla == 1) return suma * 100 + a->x + a->y;
  signed char g[25]; memcpy(g, h, 25); poner(g, p, a->x, a->y, a->z);
  int rug = 0; for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) { if (i + 1 < N) rug += abs(g[i*N+j] - g[i*N+N+j]); if (j + 1 < N) rug += abs(g[i*N+j] - g[i*N+j+1]); }
  return hueco * 3.0f + rug * 1.0f + a->z * 1.0f + (rnd(rg) % 100) * 1e-3f;
}
static int elegir(const signed char *h, int k, int regla, A *out, R *rg) {
  A a[128]; int n = lugares(h, k, a), m = -1; float c = 1e9; for (int i = 0; i < n; i++) { float w = costo(h, k, a + i, regla, rg); if (w < c) { c = w; m = i; } }
  if (m >= 0) *out = a[m]; return m >= 0;
}
static float jugar(signed char *h, int regla, R *rg) { float v = 0; A a; for (;;) { int k = sorteo(rg); if (!elegir(h, k, regla, &a, rg)) return v; poner(h, &pz[k][a.r], a.x, a.y, a.z); v += pz[k][0].v; } }

/* Valor aprendido: cuanto volumen falta por entrar desde un mapa de alturas. Tablas sobre ventanas 2x3 (y 3x2 por
   simetria), una por posicion canonica, sumadas en las 8 simetrias; aprende por diferencias temporales jugando solo. */
#define NT 12
#define TM 46656
static int vt[NT][8][6], nt; static float *W;
static void ventanas(void) {
  static int visto[25][25][2]; nt = 0;
  for (int x = 0; x + 2 <= N; x++) for (int y = 0; y + 3 <= N; y++) {
    int base[6][2], z = 0; for (int i = 0; i < 2; i++) for (int j = 0; j < 3; j++) { base[z][0] = x + i; base[z++][1] = y + j; }
    int im[8][6], min = 1 << 30; for (int s = 0; s < 8; s++) for (int q = 0; q < 6; q++) { int i = base[q][0], j = base[q][1]; if (s & 1) i = 4 - i; if (s & 2) j = 4 - j; if (s & 4) { int w = i; i = j; j = w; } im[s][q] = i * 5 + j; }
    for (int s = 0; s < 8; s++) { int lo = 99, hi = 0; for (int q = 0; q < 6; q++) { if (im[s][q] < lo) lo = im[s][q]; if (im[s][q] > hi) hi = im[s][q]; } int c = lo * 25 + hi; if (c < min) min = c; }
    if (visto[min / 25][min % 25][0]) continue; visto[min / 25][min % 25][0] = 1; memcpy(vt[nt++], im, sizeof im);
  }
  W = calloc((size_t)nt * TM, 4);
}
static inline int ix(const signed char *h, const int *c) { return ((((h[c[0]] * 6 + h[c[1]]) * 6 + h[c[2]]) * 6 + h[c[3]]) * 6 + h[c[4]]) * 6 + h[c[5]]; }
static float valor(const signed char *h) { float v = 0; for (int i = 0; i < nt; i++) for (int s = 0; s < 8; s++) v += W[i * TM + ix(h, vt[i][s])]; return v; }
static void sumar(const signed char *h, float d) { d /= nt * 8; for (int i = 0; i < nt; i++) for (int s = 0; s < 8; s++) W[i * TM + ix(h, vt[i][s])] += d; }
static int mejor(const signed char *h, int k, A *out, float *val) {
  A a[128]; int n = lugares(h, k, a), b = -1; float m = -1e9; for (int i = 0; i < n; i++) { signed char g[25]; memcpy(g, h, 25); poner(g, &pz[k][a[i].r], a[i].x, a[i].y, a[i].z); float w = valor(g); if (w > m) { m = w; b = i; } }
  if (b >= 0) { *out = a[b]; *val = m; } return b >= 0;
}
static float jugarv(signed char *h, R *rg) { float v = 0, w; A a; for (;;) { int k = sorteo(rg); if (!mejor(h, k, &a, &w)) return v; poner(h, &pz[k][a.r], a.x, a.y, a.z); v += pz[k][0].v; } }
static void evaluar(int d, int e, int M) { /* M futuros por candidato, solo los 12 mejores segun el valor */
  double S = 0, S2 = 0, O = 0, t0 = omp_get_wtime();
  #pragma omp parallel for schedule(dynamic) reduction(+:S,S2,O)
  for (int s = d; s <= e; s++) { signed char h[25] = {0}; float u = 0, w; int n = 0; R rg = {88172645463325252ull ^ ((uint64_t)s * 2654435761u)}; for (int i = 0; i < 10; i++) rnd(&rg);
    for (int i = 0; i < sl[s]; i++) { int k = sec[s][i]; A a; if (!mejor(h, k, &a, &w)) break;
      if (M) { A l[128]; int m = lugares(h, k, l), usado[128] = {0}; float vv[128], best = -1; for (int j = 0; j < m; j++) { signed char g[25]; memcpy(g, h, 25); poner(g, &pz[k][l[j].r], l[j].x, l[j].y, l[j].z); vv[j] = valor(g); }
        uint64_t sem = rnd(&rg) * 4294967291ull + 1; for (int c = 0; c < 12 && c < m; c++) { int b = -1; for (int j = 0; j < m; j++) if (!usado[j] && (b < 0 || vv[j] > vv[b])) b = j; usado[b] = 1; float q = 0;
          for (int f = 0; f < M; f++) { R r2 = {sem + f * 0x9E3779B97F4A7C15ull}; if (!r2.s) r2.s = 1; rnd(&r2); rnd(&r2); rnd(&r2); signed char g[25]; memcpy(g, h, 25); poner(g, &pz[k][l[b].r], l[b].x, l[b].y, l[b].z); q += jugarv(g, &r2); } if (q > best) { best = q; a = l[b]; } } }
      poner(h, &pz[k][a.r], a.x, a.y, a.z); u += pz[k][0].v; n++; } S += u; S2 += u * u; O += n; }
  int n = e - d + 1; double m = S / n; printf("valor aprendido, futuros %d: cajas %d-%d, %.2f %% +- %.2f, %.1f objetos, %.1f s\n", M, d, e, 100 * m, 100 * __builtin_sqrt((S2 / n - m * m) / n), O / n, omp_get_wtime() - t0); fflush(stdout);
}
static void aprender(double millones, const char *f) {
  int hilos = omp_get_max_threads(); double t0 = omp_get_wtime(); long total = millones * 1e6 / hilos;
  for (int tramo = 0; tramo < 10; tramo++) { float lr = tramo < 5 ? 0.5f : tramo < 8 ? 0.1f : 0.02f;
    #pragma omp parallel
    { R rg = {(1 + tramo * 64 + omp_get_thread_num()) * 0x9E3779B97F4A7C15ull}; for (int i = 0; i < 10; i++) rnd(&rg);
      for (long c = 0; c < total / 10; c++) { signed char h[25] = {0}, ant[25]; int hay = 0; A a; float w;
        for (;;) { int k = sorteo(&rg); int ok = mejor(h, k, &a, &w); if (hay) sumar(ant, lr * ((ok ? pz[k][0].v + w : 0) - valor(ant))); if (!ok) break; poner(h, &pz[k][a.r], a.x, a.y, a.z); memcpy(ant, h, 25); hay = 1; } } }
    printf("[%.0f s] %.1f M cajas: ", omp_get_wtime() - t0, millones * (tramo + 1) / 10); evaluar(1001, 9000, 0); }
  FILE *g = fopen(f, "wb"); fwrite(W, 4, (size_t)nt * TM, g); fclose(g);
}
int main(int c, char **v) {
  leer(v[1]); int modo = atoi(v[2]), d = atoi(v[3]), e = atoi(v[4]), M = c > 5 ? atoi(v[5]) : 0; omp_set_num_threads(c > 6 ? atoi(v[6]) : 1);
  if (modo >= 10) { ventanas(); if (modo == 10) aprender(d, v[7]); else { FILE *g = fopen(v[7], "rb"); if (!g || fread(W, 4, (size_t)nt * TM, g) != (size_t)nt * TM) exit(1); evaluar(d, e, M); } return 0; }
  double S = 0, S2 = 0, O = 0; double t0 = omp_get_wtime();
  #pragma omp parallel for schedule(dynamic) reduction(+:S,S2,O)
  for (int s = d; s <= e; s++) {
    signed char h[25] = {0}; R rg = {88172645463325252ull ^ ((uint64_t)s * 2654435761u)}; float u = 0; int n = 0; for (int i = 0; i < 10; i++) rnd(&rg);
    for (int i = 0; i < sl[s]; i++) { int k = sec[s][i]; A a;
      if (!M) { if (!elegir(h, k, modo, &a, &rg)) break; }
      else { A l[128]; int m = lugares(h, k, l), b = -1; float best = -1; if (!m) break; uint64_t sem = rnd(&rg) * 4294967291ull + 1;
        for (int j = 0; j < m; j++) { float w = 0; for (int f = 0; f < M; f++) { R r2 = {sem + f * 0x9E3779B97F4A7C15ull}; if (!r2.s) r2.s = 1; rnd(&r2); rnd(&r2); rnd(&r2);
            signed char g[25]; memcpy(g, h, 25); poner(g, &pz[k][l[j].r], l[j].x, l[j].y, l[j].z); w += jugar(g, modo, &r2); } if (w > best) { best = w; b = j; } }
        a = l[b]; }
      poner(h, &pz[k][a.r], a.x, a.y, a.z); u += pz[k][0].v; n++; }
    S += u; S2 += u * u; O += n;
  }
  int n = e - d + 1; double m = S / n; printf("regla %d futuros %d: %d cajas, %.2f %% +- %.2f, %.1f objetos, %.1f s\n", modo, M, n, 100 * m, 100 * __builtin_sqrt((S2 / n - m * m) / n), O / n, omp_get_wtime() - t0);
}
