# EMIT–Sentinel-2 fusion with HyperCoast

[Open the notebook in Colab](https://colab.research.google.com/github/bingqing-liu/EMIT-Sentinel2-Fusion/blob/main/EMIT-Sentinel2-Fusion.ipynb) · [View saved notebook outputs](./EMIT-Sentinel2-Fusion.ipynb)

This four-cell notebook calls the pinned HyperCoast preview's public fusion function on two aligned Matagorda Bay, Texas GeoTIFFs. Run all four cells to download the example, fuse the full valid overlap, compare RGB images, and plot matched water and vegetation spectra. No login, HDF5 or retraining is needed. The October 6–7, 2024 acquisitions are about 25 h 44 min apart. This example demonstrates fusion, not seagrass mapping accuracy.

The original PSRT source is fetched from [Mugunthan98/EMIT_S2_fusion](https://github.com/Mugunthan98/EMIT_S2_fusion). The pretrained weights and training normalization are unchanged. The previously saved Terrebonne Bay output remains at the bottom of the notebook.
