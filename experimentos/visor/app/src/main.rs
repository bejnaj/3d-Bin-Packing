//! Visor de escritorio de IR-BPP: la caja en 3D (objetos, candidatos y empujones) y el avance de los experimentos.
//! Lee todo del servidor `experimentos/visor/servidor.py` (por defecto http://127.0.0.1:8765).
//!
//!   irbpp-visor [--url http://127.0.0.1:8765] [--widget]
//!
//! --widget: ventana chica sin bordes, panel abajo y cámara girando sola, para dejarla fija en el escritorio.
//! Gasta poco: redibuja a ~4 cuadros por segundo si nadie la toca y pide datos cada 2 s.

use serde::Deserialize;
use std::collections::HashMap;
use std::io::{BufReader, Cursor};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use three_d::*;

#[derive(Deserialize, Clone, Default)]
struct Objeto {
    malla: String,
    pos: [f32; 3],
    quat: [f32; 4],
    #[serde(default)]
    nuevo: bool,
}

#[derive(Deserialize, Clone, Default)]
struct Candidato {
    giro: i32,
    x: f32,
    y: f32,
    z: f32,
    q: f32,
}

#[derive(Deserialize, Clone, Default)]
struct Estado {
    caja: i64,
    paso: i64,
    #[serde(default)]
    terminado: bool,
    utilizacion: f32,
    contenedor: Vec<f32>,
    objetos: Vec<Objeto>,
    #[serde(default)]
    candidatos: Vec<Candidato>,
    #[serde(default)]
    empuje: Option<serde_json::Value>,
    hora: String,
    #[serde(default)]
    corrida: Option<String>,
}

#[derive(Deserialize, Clone, Default)]
struct Resultado {
    cajas: i64,
    dif: f64,
    ee: Option<f64>,
    mejor: i64,
    peor: i64,
}

#[derive(Deserialize, Clone, Default)]
struct Tarea {
    nombre: String,
    estado: String,
    total: f64,
    #[serde(default)]
    hecho: Option<f64>,
    #[serde(default)]
    resultado: Option<Resultado>,
}

#[derive(Deserialize, Clone, Default)]
struct Avance {
    tareas: Vec<Tarea>,
    memoria_mb: Option<i64>,
    carga: f64,
    vigilancia: Option<String>,
}

#[derive(Default)]
struct Compartido {
    estado: Option<Estado>,
    version: u64,
    avance: Option<Avance>,
    mallas: HashMap<String, (Vec<Vec3>, Vec<u32>)>,
    error: Option<String>,
}

fn pedir_texto(url: &str) -> Result<String, String> {
    let mut r = ureq::get(url).call().map_err(|e| e.to_string())?;
    r.body_mut().read_to_string().map_err(|e| e.to_string())
}

fn parsear_obj(bytes: &[u8]) -> (Vec<Vec3>, Vec<u32>) {
    let mut lector = BufReader::new(Cursor::new(bytes));
    let opciones = tobj::LoadOptions { triangulate: true, single_index: true, ..Default::default() };
    let mut pos = Vec::new();
    let mut ind = Vec::new();
    if let Ok((modelos, _)) = tobj::load_obj_buf(&mut lector, &opciones, |_| Err(tobj::LoadError::OpenFileFailed)) {
        for m in modelos {
            let base = pos.len() as u32;
            for v in m.mesh.positions.chunks(3) {
                pos.push(vec3(v[0], v[1], v[2]));
            }
            ind.extend(m.mesh.indices.iter().map(|i| i + base));
        }
    }
    (pos, ind)
}

/// Hilo que pide datos al servidor: estado cada 2 s, avance cada 10 s, mallas nuevas cuando aparecen.
fn hilo_red(url: String, compartido: Arc<Mutex<Compartido>>) {
    let mut firma = String::new();
    let mut ultimo_avance = Instant::now() - Duration::from_secs(60);
    loop {
        match pedir_texto(&format!("{url}/api/estado")).and_then(|t| serde_json::from_str::<Option<Estado>>(&t).map_err(|e| e.to_string())) {
            Ok(Some(e)) => {
                let nueva = format!("{}{}{}", e.caja, e.paso, e.hora);
                if nueva != firma {
                    let faltan: Vec<String> = {
                        let c = compartido.lock().unwrap();
                        e.objetos.iter().map(|o| o.malla.clone()).filter(|m| !c.mallas.contains_key(m)).collect()
                    };
                    for m in faltan {
                        if let Ok(mut r) = ureq::get(&format!("{url}/mallas/{m}")).call() {
                            if let Ok(b) = r.body_mut().read_to_vec() {
                                let malla = parsear_obj(&b);
                                compartido.lock().unwrap().mallas.insert(m, malla);
                            }
                        }
                    }
                    let mut c = compartido.lock().unwrap();
                    c.estado = Some(e);
                    c.version += 1;
                    c.error = None;
                    firma = nueva;
                }
            }
            Ok(None) => compartido.lock().unwrap().error = Some("todavía no hay cajas en vivo".into()),
            Err(err) => compartido.lock().unwrap().error = Some(format!("sin conexión con el servidor: {err}")),
        }
        if ultimo_avance.elapsed() > Duration::from_secs(10) {
            if let Ok(a) = pedir_texto(&format!("{url}/api/avance")).and_then(|t| serde_json::from_str::<Avance>(&t).map_err(|e| e.to_string())) {
                compartido.lock().unwrap().avance = Some(a);
            }
            ultimo_avance = Instant::now();
        }
        std::thread::sleep(Duration::from_secs(2));
    }
}

fn color_de(nombre: &str) -> Srgba {
    // Tonos cartón: el color no significa nada, así que solo varía la luminosidad.
    const CARTON: [(u8, u8, u8); 5] = [(0x8f, 0x85, 0x76), (0x9c, 0x92, 0x83), (0x7f, 0x76, 0x6a), (0xa8, 0x9f, 0x90), (0x87, 0x7e, 0x71)];
    let mut h: u32 = 0;
    for c in nombre.bytes() {
        h = h.wrapping_mul(31).wrapping_add(c as u32);
    }
    let (r, g, b) = CARTON[(h % 5) as usize];
    Srgba::new(r, g, b, 255)
}

fn coma(v: f64, d: usize) -> String {
    let t = format!("{:.*}", d, v.abs()).replace('.', ",");
    if v < 0.0 { format!("−{t}") } else { t }
}

fn material(ctx: &Context, c: Srgba) -> PhysicalMaterial {
    PhysicalMaterial::new_opaque(ctx, &CpuMaterial { albedo: c, roughness: 0.7, metallic: 0.0, ..Default::default() })
}

fn barra(ctx: &Context, a: Vec3, b: Vec3, r: f32, c: Srgba) -> Gm<Mesh, PhysicalMaterial> {
    let d = b - a;
    let largo = d.magnitude().max(1e-4);
    let mut g = Gm::new(Mesh::new(ctx, &CpuMesh::cylinder(8)), material(ctx, c));
    let rot = Quat::from_arc(vec3(1.0, 0.0, 0.0), d / largo, None);
    g.set_transformation(Mat4::from_translation(a) * Mat4::from(rot) * Mat4::from_nonuniform_scale(largo, r, r));
    g
}

fn bola(ctx: &Context, p: Vec3, r: f32, c: Srgba) -> Gm<Mesh, PhysicalMaterial> {
    let mut g = Gm::new(Mesh::new(ctx, &CpuMesh::sphere(10)), material(ctx, c));
    g.set_transformation(Mat4::from_translation(p) * Mat4::from_scale(r));
    g
}

fn construir(ctx: &Context, e: &Estado, mallas: &HashMap<String, (Vec<Vec3>, Vec<u32>)>) -> Vec<Gm<Mesh, PhysicalMaterial>> {
    let mut v = Vec::new();
    let d = if e.contenedor.len() >= 3 { vec3(e.contenedor[0], e.contenedor[1], e.contenedor[2]) } else { vec3(32.0, 32.0, 30.0) };
    let rosa = Srgba::new(245, 194, 231, 255);
    let borde = Srgba::new(58, 65, 82, 255);
    let esq = [vec3(0.0, 0.0, 0.0), vec3(d.x, 0.0, 0.0), vec3(d.x, d.y, 0.0), vec3(0.0, d.y, 0.0)];
    for i in 0..4 {
        let (a, b) = (esq[i], esq[(i + 1) % 4]);
        let up = vec3(0.0, 0.0, d.z);
        v.push(barra(ctx, a, b, 0.1, borde));
        v.push(barra(ctx, a + up, b + up, 0.1, borde));
        v.push(barra(ctx, a, a + up, 0.1, borde));
    }
    let mut piso = Gm::new(Mesh::new(ctx, &CpuMesh::square()), material(ctx, Srgba::new(17, 20, 28, 255)));
    piso.set_transformation(Mat4::from_translation(vec3(d.x / 2.0, d.y / 2.0, -0.02)) * Mat4::from_nonuniform_scale(d.x / 2.0, d.y / 2.0, 1.0));
    v.push(piso);
    for o in &e.objetos {
        if let Some((pos, ind)) = mallas.get(&o.malla) {
            if pos.is_empty() {
                continue;
            }
            let mut cpu = CpuMesh { positions: Positions::F32(pos.clone()), indices: Indices::U32(ind.clone()), ..Default::default() };
            cpu.compute_normals();
            let c = if o.nuevo { rosa } else { color_de(&o.malla) };
            let mut g = Gm::new(Mesh::new(ctx, &cpu), material(ctx, c));
            let q = Quat::new(o.quat[3], o.quat[0], o.quat[1], o.quat[2]);
            g.set_transformation(Mat4::from_translation(vec3(o.pos[0], o.pos[1], o.pos[2])) * Mat4::from(q));
            v.push(g);
        }
    }
    for (i, c) in e.candidatos.iter().enumerate() {
        let col = if i == 0 { rosa } else { Srgba::new(122, 130, 150, 255) };
        v.push(bola(ctx, vec3(c.x, c.y, c.z + 0.6), if i == 0 { 0.6 } else { 0.35 }, col));
    }
    if let Some(emp) = &e.empuje {
        let inicio = emp.get("inicio").and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect::<Vec<_>>());
        let elegido = emp.get("elegido").and_then(|x| x.as_i64());
        if let (Some(ini), Some(pr)) = (inicio, emp.get("pruebas").and_then(|x| x.as_array())) {
            if ini.len() == 3 {
                for (i, t) in pr.iter().enumerate() {
                    let fin = t.get(3).and_then(|x| x.as_array()).map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect::<Vec<_>>());
                    if let Some(f) = fin {
                        if f.len() != 3 {
                            continue;
                        }
                        let valido = !t.get(0).map(|x| x.is_null()).unwrap_or(true);
                        let col = if elegido == Some(i as i64) { rosa } else if valido { Srgba::new(163, 169, 184, 255) } else { Srgba::new(229, 72, 77, 255) };
                        v.push(barra(ctx, vec3(ini[0], ini[1], ini[2]), vec3(f[0], f[1], f[2]), 0.15, col));
                    }
                }
            }
        }
    }
    v
}

fn panel(ui: &mut egui::Ui, e: Option<&Estado>, a: Option<&Avance>, error: Option<&String>, compacto: bool) {
    let rosa = egui::Color32::from_rgb(245, 194, 231);
    if let Some(e) = e {
        ui.label(egui::RichText::new(format!("{} % lleno", coma(e.utilizacion as f64, 1))).size(28.0).color(egui::Color32::from_rgb(238, 240, 245)));
        ui.label(format!("Caja {} · paso {}{} · {} objetos · último dato {}", e.caja, e.paso, if e.terminado { " · terminada" } else { "" }, e.objetos.len(), e.hora.get(11..16).unwrap_or("")));
        if let Some(c) = &e.corrida {
            ui.small(c);
        }
    }
    if let Some(err) = error {
        ui.colored_label(egui::Color32::from_rgb(243, 139, 168), err);
    }
    ui.separator();
    if let Some(a) = a {
        // Primero lo que corre; en el widget caben pocas, así que las terminadas más antiguas se omiten.
        let mut orden: Vec<&Tarea> = a.tareas.iter().filter(|t| t.estado == "active").collect();
        orden.extend(a.tareas.iter().rev().filter(|t| t.estado != "active"));
        if compacto {
            orden.truncate(3);
        }
        for t in orden {
            let hecho = t.hecho.unwrap_or(0.0);
            let lista = t.total > 0.0 && hecho >= t.total;
            let frac = if t.total > 0.0 { (hecho / t.total).clamp(0.0, 1.0) } else { 0.0 };
            let vivo = t.estado == "active";
            ui.horizontal(|ui| {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.0, if vivo || lista { egui::Color32::from_rgb(76, 195, 138) } else { egui::Color32::from_rgb(229, 72, 77) });
                ui.label(egui::RichText::new(&t.nombre).color(egui::Color32::from_rgb(238, 240, 245)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.small(format!("{} de {}", hecho as i64, t.total as i64));
                });
            });
            ui.add(egui::ProgressBar::new(frac as f32).desired_height(4.0).fill(rosa));
            if lista {
                ui.small(egui::RichText::new("Lista").color(egui::Color32::from_rgb(76, 195, 138)));
            } else if !vivo {
                ui.colored_label(egui::Color32::from_rgb(229, 72, 77), "Detenida");
            }
            if let Some(r) = &t.resultado {
                let ee = r.ee.map(|x| format!(" ± {}", coma(x, 2))).unwrap_or_default();
                let signo = if r.dif > 0.0 { "+" } else { "" };
                let pl = |n: i64, a: &str| format!("{n} {a}{}", if n == 1 { "" } else { "es" });
                ui.small(format!("{signo}{}{} puntos frente a IR-BPP en {} cajas · {}, {}", coma(r.dif, 2), ee, r.cajas, pl(r.mejor, "mejor"), pl(r.peor, "peor")));
            }
            if !compacto {
                ui.add_space(4.0);
            }
        }
        ui.small(format!("memoria libre {} MB · carga {} / 8 hilos", a.memoria_mb.unwrap_or(0), coma(a.carga, 1)));
        if !compacto {
            if let Some(v) = &a.vigilancia {
                ui.small(format!("Vigilante: {v}"));
            }
        }
    } else {
        ui.label("Esperando el avance…");
    }
    if !compacto {
        if let Some(e) = e {
            if !e.candidatos.is_empty() {
                ui.separator();
                ui.label("Lugares candidatos para el objeto siguiente");
                for (i, c) in e.candidatos.iter().take(6).enumerate() {
                    ui.small(format!("{}. giro {}° · ({:.0}, {:.0}) cm · nota Q {}", i + 1, c.giro * 45, c.x, c.y, coma(c.q as f64, 3)));
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let widget = args.iter().any(|a| a == "--widget");
    let url = args.iter().position(|a| a == "--url").and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| "http://127.0.0.1:8765".into());
    let compartido = Arc::new(Mutex::new(Compartido::default()));
    {
        let (u, c) = (url.clone(), compartido.clone());
        std::thread::spawn(move || hilo_red(u, c));
    }
    let ventana = Window::new(WindowSettings {
        title: if widget { "irbpp-visor-widget".into() } else { "IR-BPP en vivo".into() },
        initial_size: Some(if widget { (380, 560) } else { (1200, 760) }),
        min_size: (240, 240),
        borderless: widget,
        ..Default::default()
    })
    .unwrap();
    let ctx = ventana.gl();
    let objetivo = vec3(16.0, 16.0, 10.0);
    let mut camara = Camera::new_perspective(ventana.viewport(), vec3(70.0, -55.0, 60.0), objetivo, vec3(0.0, 0.0, 1.0), degrees(40.0), 0.5, 2000.0);
    let mut control = OrbitControl::new(objetivo, 10.0, 400.0);
    let ambiente = AmbientLight::new(&ctx, 0.45, Srgba::WHITE);
    let sol = DirectionalLight::new(&ctx, 2.2, Srgba::WHITE, vec3(-0.4, 0.3, -1.0));
    let mut gui = three_d::GUI::new(&ctx);
    let mut escena: Vec<Gm<Mesh, PhysicalMaterial>> = Vec::new();
    let mut version = 0u64;
    let mut ultimo_toque = Instant::now() - Duration::from_secs(60);

    ventana.render_loop(move |mut fi| {
        let (estado, avance, error, nueva) = {
            let c = compartido.lock().unwrap();
            let nueva = c.version != version;
            if nueva {
                version = c.version;
                if let Some(e) = &c.estado {
                    escena = construir(&ctx, e, &c.mallas);
                }
            }
            (c.estado.clone(), c.avance.clone(), c.error.clone(), nueva)
        };
        if !fi.events.is_empty() {
            ultimo_toque = Instant::now();
        }
        let dpr = fi.device_pixel_ratio;
        let mut ocupado = 0.0f32;
        gui.update(&mut fi.events, fi.accumulated_time, fi.viewport, dpr, |ui| {
            let mut v = egui::Visuals::dark();
            v.panel_fill = egui::Color32::from_rgb(7, 8, 13);
            v.window_fill = egui::Color32::from_rgb(17, 20, 28);
            v.extreme_bg_color = egui::Color32::from_rgb(26, 30, 40);
            v.override_text_color = Some(egui::Color32::from_rgb(163, 169, 184));
            v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(238, 240, 245, 20));
            ui.ctx().set_visuals(v);
            ocupado = if widget {
                egui::Panel::bottom("panel")
                    .show_inside(ui, |ui| panel(ui, estado.as_ref(), avance.as_ref(), error.as_ref(), true))
                    .response.rect.height()
            } else {
                egui::Panel::right("panel").default_size(320.0).show_inside(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| panel(ui, estado.as_ref(), avance.as_ref(), error.as_ref(), false));
                })
                .response.rect.width()
            };
        });
        let vp = fi.viewport;
        let px = (ocupado * dpr) as u32;
        let vista = if widget {
            Viewport { x: 0, y: px as i32, width: vp.width, height: vp.height.saturating_sub(px).max(1) }
        } else {
            Viewport { x: 0, y: 0, width: vp.width.saturating_sub(px).max(1), height: vp.height }
        };
        camara.set_viewport(vista);
        control.handle_events(&mut camara, &mut fi.events);
        if widget && ultimo_toque.elapsed() > Duration::from_secs(5) {
            camara.rotate_around_with_fixed_up(objetivo, 0.6, 0.0);
        }
        fi.screen()
            .clear(ClearState::color_and_depth(0.043, 0.051, 0.078, 1.0, 1.0))
            .render(&camara, &escena, &[&ambiente, &sol])
            .write(|| gui.render())
            .unwrap();
        // Ahorro: si nadie la toca, ~4 cuadros por segundo (el widget, ~8 para que el giro se vea suave).
        if !nueva && ultimo_toque.elapsed() > Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(if widget { 120 } else { 250 }));
        }
        FrameOutput::default()
    });
}
