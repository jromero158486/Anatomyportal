import "@kitware/vtk.js/Rendering/Profiles/Geometry";
import "@kitware/vtk.js/Rendering/Profiles/Volume";
import vtkDataArray from "@kitware/vtk.js/Common/Core/DataArray";
import vtkCellArray from "@kitware/vtk.js/Common/Core/CellArray";
import vtkPoints from "@kitware/vtk.js/Common/Core/Points";
import vtkImageData from "@kitware/vtk.js/Common/DataModel/ImageData";
import vtkPolyData from "@kitware/vtk.js/Common/DataModel/PolyData";
import vtkColorTransferFunction from "@kitware/vtk.js/Rendering/Core/ColorTransferFunction";
import vtkPiecewiseFunction from "@kitware/vtk.js/Common/DataModel/PiecewiseFunction";
import vtkVolume from "@kitware/vtk.js/Rendering/Core/Volume";
import vtkVolumeMapper from "@kitware/vtk.js/Rendering/Core/VolumeMapper";
import vtkActor from "@kitware/vtk.js/Rendering/Core/Actor";
import vtkCellPicker from "@kitware/vtk.js/Rendering/Core/CellPicker";
import vtkMapper from "@kitware/vtk.js/Rendering/Core/Mapper";
import vtkGenericRenderWindow from "@kitware/vtk.js/Rendering/Misc/GenericRenderWindow";
import { hexToRgb, type MeshData } from "./api";
import type { Surface } from "./surface";

type Actor = ReturnType<typeof vtkActor.newInstance>;
type Volume = ReturnType<typeof vtkVolume.newInstance>;

/** vtk.js (WebGL2) fallback input for volume rendering: 8-bit scan + RGBA LUT over 0..255. */
export type VtkVolumeInput = {
  data: Uint8Array;
  dims: number[];
  spacing: number[];
  origin: number[];
  direction: number[];
  lut: Uint8Array;
  unitMm: number;
};

export class OrganView {
  private grw = vtkGenericRenderWindow.newInstance({ background: [0.04, 0.05, 0.07], listenWindowResize: true });
  private actors = new Map<number, Actor>();
  private byActor = new Map<Actor, number>();
  private picker = vtkCellPicker.newInstance();
  private selected = 0;
  private draft: Actor | null = null;
  private prediction: Actor | null = null;
  private volume: Volume | null = null;

  constructor(container: HTMLDivElement, onPick: (id: number) => void) {
    this.grw.setContainer(container);
    this.grw.resize();
    this.picker.setPickFromList(true);
    this.picker.setTolerance(0);
    let down: [number, number] | null = null;
    container.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
    container.addEventListener("pointerup", (e) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
      onPick(this.pickAt(e.clientX, e.clientY));
    });
  }

  private static poly(positions: Float32Array, normals: Float32Array, indices: Uint32Array) {
    const poly = vtkPolyData.newInstance();
    const pts = vtkPoints.newInstance();
    pts.setData(positions, 3);
    poly.setPoints(pts);
    const n = indices.length / 3;
    const cells = new Uint32Array(n * 4);
    for (let t = 0; t < n; t++) cells.set([3, indices[3 * t], indices[3 * t + 1], indices[3 * t + 2]], 4 * t);
    poly.setPolys(vtkCellArray.newInstance({ values: cells }));
    poly.getPointData().setNormals(vtkDataArray.newInstance({ name: "Normals", numberOfComponents: 3, values: normals }));
    return poly;
  }

  /** The user's drawn region, rebuilt after each edit; not pickable. */
  setDraft(surface: Surface | null): void {
    this.draft = this.overlay(this.draft, surface, [1, 0.84, 0.04]);
  }

  /** A model's predicted surface for the selected organ; not pickable. */
  setPrediction(surface: Surface | null): void {
    this.prediction = this.overlay(this.prediction, surface, [0.2, 0.85, 0.95]);
  }

  private overlay(actor: Actor | null, surface: Surface | null, color: [number, number, number]): Actor | null {
    const renderer = this.grw.getRenderer();
    if (!surface) {
      if (actor) renderer.removeActor(actor);
      actor = null;
    } else {
      const mapper = vtkMapper.newInstance();
      mapper.setInputData(OrganView.poly(surface.positions, surface.normals, surface.indices));
      if (!actor) {
        actor = vtkActor.newInstance();
        actor.getProperty().setColor(...color);
        actor.getProperty().setSpecular(0.4);
        actor.getProperty().setSpecularPower(30);
        renderer.addActor(actor);
      }
      actor.setMapper(mapper);
    }
    queueMicrotask(() => this.select(this.selected));
    return actor;
  }

  private triangles(actor: Actor | null): number {
    const poly = actor?.getMapper()?.getInputData() as ReturnType<typeof vtkPolyData.newInstance> | undefined;
    return poly ? poly.getPolys().getNumberOfCells() : 0;
  }

  get draftTriangles(): number {
    return this.triangles(this.draft);
  }

  get predictionTriangles(): number {
    return this.triangles(this.prediction);
  }

  setMeshes(meshes: MeshData[]): void {
    const renderer = this.grw.getRenderer();
    for (const m of meshes) {
      const poly = OrganView.poly(m.positions, m.normals, m.indices);
      const mapper = vtkMapper.newInstance();
      mapper.setInputData(poly);
      const actor = vtkActor.newInstance();
      actor.setMapper(mapper);
      const [r, g, b] = hexToRgb(m.color).map((v) => v / 255);
      actor.getProperty().setColor(r, g, b);
      actor.getProperty().setSpecular(0.25);
      actor.getProperty().setSpecularPower(20);
      renderer.addActor(actor);
      this.picker.addPickList(actor);
      this.actors.set(m.id, actor);
      this.byActor.set(actor, m.id);
    }
    this.resetCamera();
  }

  resetCamera(): void {
    const renderer = this.grw.getRenderer();
    const cam = renderer.getActiveCamera();
    // LPS world: look from anterior (-Y) with head (+Z) up.
    cam.setFocalPoint(0, 0, 0);
    cam.setPosition(0, -1, 0);
    cam.setViewUp(0, 0, 1);
    renderer.resetCamera();
    this.grw.getRenderWindow().render();
  }

  pickAt(clientX: number, clientY: number): number {
    const view = this.grw.getApiSpecificRenderWindow();
    const rect = view.getCanvas()!.getBoundingClientRect();
    const [w, h] = view.getSize();
    const x = ((clientX - rect.left) / rect.width) * w;
    const y = h - ((clientY - rect.top) / rect.height) * h;
    this.picker.pick([x, y, 0], this.grw.getRenderer());
    const actor = this.picker.getActors()[0] as Actor | undefined;
    return actor ? (this.byActor.get(actor) ?? 0) : 0;
  }

  /** Client coordinates of a world point (for tests and tooltips). */
  toClient(world: [number, number, number]): [number, number] {
    const view = this.grw.getApiSpecificRenderWindow();
    const rect = view.getCanvas()!.getBoundingClientRect();
    const [w, h] = view.getSize();
    const [x, y] = view.worldToDisplay(world[0], world[1], world[2], this.grw.getRenderer());
    return [rect.left + (x / w) * rect.width, rect.top + (1 - y / h) * rect.height];
  }

  select(id: number): void {
    this.selected = id;
    for (const [lid, actor] of this.actors) {
      const on = id === 0 || lid === id;
      // A drawn region sits inside its organ: see-through organs keep it visible.
      actor.getProperty().setOpacity(on ? (this.draft || this.prediction ? 0.3 : 1) : 0.12);
      actor.getProperty().setAmbient(lid === id ? 0.25 : 0);
    }
    this.grw.getRenderWindow().render();
  }

  get selection(): number {
    return this.selected;
  }

  /** Row-major world→clip matrix of the current camera (OpenGL clip space). */
  worldToClip(): number[] {
    const [w, h] = this.grw.getApiSpecificRenderWindow().getSize();
    return Array.from(this.grw.getRenderer().getActiveCamera().getCompositeProjectionMatrix(w / Math.max(1, h), -1, 1));
  }

  onCamera(cb: () => void): () => void {
    const sub = this.grw.getRenderer().getActiveCamera().onModified(cb);
    return () => sub.unsubscribe();
  }

  get canvas(): HTMLCanvasElement {
    return this.grw.getApiSpecificRenderWindow().getCanvas()!;
  }

  render(): void {
    this.grw.getRenderWindow().render();
  }

  /** vtk.js volume rendering (organ surfaces hidden while it is on); null removes it. */
  setVolume(v: VtkVolumeInput | null): void {
    const renderer = this.grw.getRenderer();
    if (this.volume) renderer.removeVolume(this.volume);
    this.volume = null;
    for (const a of this.actors.values()) a.setVisibility(!v);
    if (v) {
      const img = vtkImageData.newInstance();
      img.setDimensions([v.dims[0], v.dims[1], v.dims[2]]);
      img.setSpacing([v.spacing[0], v.spacing[1], v.spacing[2]]);
      img.setOrigin([v.origin[0], v.origin[1], v.origin[2]]);
      img.setDirection(Float32Array.from(v.direction));
      img.getPointData().setScalars(vtkDataArray.newInstance({ name: "scan", numberOfComponents: 1, values: v.data }));
      const ctf = vtkColorTransferFunction.newInstance();
      const otf = vtkPiecewiseFunction.newInstance();
      for (let k = 0; k < 256; k++) {
        ctf.addRGBPoint(k, v.lut[4 * k] / 255, v.lut[4 * k + 1] / 255, v.lut[4 * k + 2] / 255);
        otf.addPoint(k, v.lut[4 * k + 3] / 255);
      }
      const mapper = vtkVolumeMapper.newInstance();
      mapper.setInputData(img);
      mapper.setSampleDistance(0.8 * v.unitMm);
      const vol = vtkVolume.newInstance();
      vol.setMapper(mapper);
      const prop = vol.getProperty();
      prop.setRGBTransferFunction(0, ctf);
      prop.setScalarOpacity(0, otf);
      prop.setScalarOpacityUnitDistance(0, v.unitMm);
      prop.setInterpolationTypeToLinear();
      prop.setShade(true);
      prop.setAmbient(0.3);
      prop.setDiffuse(0.7);
      prop.setSpecular(0);
      renderer.addVolume(vol);
      this.volume = vol;
    }
    this.render();
  }

  destroy(): void {
    this.grw.delete();
  }
}
