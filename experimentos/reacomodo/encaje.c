// Geometría del reacomodo sobre mapas de alturas de 32x32 celdas de 1 cm. gcc -O3 -march=native -shared -fPIC
#include <math.h>
#include <string.h>
#define N 32
#define EPS 1e-6
typedef struct { int nx, ny; double alto; double bot[N*N], top[N*N]; unsigned char m[N*N]; } Forma;
int tam(void) { return (int)sizeof(Forma); }

// Alturas mínima y máxima de la malla en los rayos (i*h+s, j*h+s), con x0,y0 como origen. bot=1e9 / top=-1e9 si no hay malla.
void raster(const double *V, const int *F, int nf, int nx, int ny, double h, double s, double *bot, double *top) {
  for (int k = 0; k < nx*ny; k++) { bot[k] = 1e9; top[k] = -1e9; }
  for (int t = 0; t < nf; t++) {
    const double *a = V+3*F[3*t], *b = V+3*F[3*t+1], *c = V+3*F[3*t+2];
    double d = (b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1]);
    if (fabs(d) < 1e-14) continue;
    double x0 = fmin(a[0], fmin(b[0], c[0])), x1 = fmax(a[0], fmax(b[0], c[0]));
    double y0 = fmin(a[1], fmin(b[1], c[1])), y1 = fmax(a[1], fmax(b[1], c[1]));
    int i0 = (int)fmax(0, ceil((x0-s)/h)), i1 = (int)fmin(nx-1, floor((x1-s)/h));
    int j0 = (int)fmax(0, ceil((y0-s)/h)), j1 = (int)fmin(ny-1, floor((y1-s)/h));
    for (int i = i0; i <= i1; i++) for (int j = j0; j <= j1; j++) {
      double x = i*h+s, y = j*h+s;
      double u = ((x-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(y-a[1]))/d, v = ((b[0]-a[0])*(y-a[1]) - (x-a[0])*(b[1]-a[1]))/d;
      if (u < -1e-9 || v < -1e-9 || u+v > 1+1e-9) continue;
      double z = a[2] + u*(b[2]-a[2]) + v*(c[2]-a[2]);
      if (z < bot[i*ny+j]) bot[i*ny+j] = z;
      if (z > top[i*ny+j]) top[i*ny+j] = z;
    }
  }
}

// Altura de apoyo; corta (devuelve 1e9) apenas supera zmax. La regla es la de IR-BPP (space.get_possible_position).
static inline double apoyo(const double *H, const Forma *f, int x, int y, double zmax) {
  double z = 0;
  for (int i = 0; i < f->nx; i++) {
    const double *h = H + (x+i)*N + y, *b = f->bot + i*f->ny; const unsigned char *m = f->m + i*f->ny;
    for (int j = 0; j < f->ny; j++) if (m[j] && h[j]-b[j] > z) z = h[j]-b[j];
    if (z > zmax) return 1e9;
  }
  return z;
}

// Todos los lugares válidos: out = (z, giro, x, y)
int lugares(const double *H, const Forma *fs, int n, double techo, double *out, int max) {
  int k = 0;
  for (int r = 0; r < n; r++) for (int x = 0; x + fs[r].nx <= N; x++) for (int y = 0; y + fs[r].ny <= N; y++) {
    double zm = techo - fs[r].alto + EPS, z = apoyo(H, fs+r, x, y, zm);
    if (z <= zm && k < max) { out[4*k] = z; out[4*k+1] = r; out[4*k+2] = x; out[4*k+3] = y; k++; }
  }
  return k;
}

void poner(double *H, const Forma *f, int x, int y, double z) {
  for (int i = 0; i < f->nx; i++) for (int j = 0; j < f->ny; j++) if (f->m[i*f->ny+j]) {
    double t = z + f->top[i*f->ny+j]; if (t > H[(x+i)*N+y+j]) H[(x+i)*N+y+j] = t; }
}

// Lugar más bajo de cualquiera de los giros; 0 si no cabe.
int mejor(const double *H, const Forma *fs, int n, double techo, double *out) {
  double zb = 1e9;
  for (int r = 0; r < n; r++) for (int x = 0; x + fs[r].nx <= N; x++) for (int y = 0; y + fs[r].ny <= N; y++) {
    double zm = fmin(techo - fs[r].alto + EPS, zb), z = apoyo(H, fs+r, x, y, zm);
    if (z <= zm && z < zb) { zb = z; out[0] = z; out[1] = r; out[2] = x; out[3] = y; }
  }
  return zb < 1e8;
}

// Para cada lugar P (np filas) del primer objeto: ¿cabe después el segundo? Devuelve cuántos sirven y el de menor suma final de alturas.
int parejas(const double *H, const Forma *f1, const double *P, int np, const Forma *f2, int n2, double techo, double *out) {
  int k = 0; double sb = 1e18, G[N*N], q[4];
  for (int i = 0; i < np; i++) {
    const double *p = P+4*i;
    memcpy(G, H, sizeof G); poner(G, f1+(int)p[1], (int)p[2], (int)p[3], p[0]);
    if (!mejor(G, f2, n2, techo, q)) continue;
    k++; poner(G, f2+(int)q[1], (int)q[2], (int)q[3], q[0]);
    double s = 0; for (int c = 0; c < N*N; c++) s += G[c];
    if (s < sb) { sb = s; memcpy(out, p, 32); memcpy(out+4, q, 32); }
  }
  return k;
}
