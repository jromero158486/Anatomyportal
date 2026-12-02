declare module "@kitware/vtk.js/Filters/General/ImageMarchingCubes" {
  import type vtkImageData from "@kitware/vtk.js/Common/DataModel/ImageData";
  import type vtkPolyData from "@kitware/vtk.js/Common/DataModel/PolyData";
  type Instance = {
    setInputData(image: ReturnType<typeof vtkImageData.newInstance>): void;
    getOutputData(): ReturnType<typeof vtkPolyData.newInstance>;
  };
  const vtkImageMarchingCubes: {
    newInstance(init?: { contourValue?: number; computeNormals?: boolean; mergePoints?: boolean }): Instance;
  };
  export default vtkImageMarchingCubes;
}

declare module "@kitware/vtk.js/Filters/Core/PolyDataNormals" {
  import type vtkPolyData from "@kitware/vtk.js/Common/DataModel/PolyData";
  type Poly = ReturnType<typeof vtkPolyData.newInstance>;
  const vtkPolyDataNormals: {
    newInstance(init?: { computeCellNormals?: boolean }): {
      setInputData(poly: Poly): void;
      getOutputData(): Poly;
    };
  };
  export default vtkPolyDataNormals;
}

declare module "@kitware/vtk.js/Filters/General/ImageMarchingCubes/caseTable" {
  const caseTable: { getCase(index: number): number[]; getEdge(eid: number): [number, number] };
  export default caseTable;
}
