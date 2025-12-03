# Custom Paint-by-Numbers Generator
## Description
This app is a Streamlit-based paint-by-numbers generator and explorer. In Tab 1 (Generate Project) you upload an image, choose output size (inches + DPI), pick how many colors to use from a fixed acrylic palette, control region granularity, and enforce a minimum physical region size (e.g., ≥0.04" edge). The app quantizes the image to the selected palette, merges tiny regions, and outputs a color reference image, a clean outline (boundaries only), and a compressed .npz project file that encodes labels + color mapping. In Tab 2 (Interactive Coloring) you load that project file, get a clickable outline, and can click any region to toggle all regions of that color on/off; the app fills those regions with their actual paint color, shows a toast with the paint number, name, hex, and region count, and displays the final full quantized image below for reference.

* note that the color palette was based on HissiCo Acrylic Paint Set of 99 Colors ([Link](https://www.amazon.com/gp/product/B0CLCY928B/))

---
### Original vs Generated
With settings below here is the output
- DPI = 72
- Number of colors = 64
- Granularity = 2
<div style="display: flex; gap: 10px;">
  <img src="images/1.jpg" width="45%">
  <img src="images/1-gen.png" width="45%">
</div>
<div style="display: flex; gap: 10px;">
  <img src="images/2.jpg" width="45%">
  <img src="images/2-gen.png" width="45%">
</div>

---

# To-do
- coloring tab
    - display regions of the same color on click in interactive view
    - zoom in and out of interactive tab