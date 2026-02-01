#import packages
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib as mplot
from sklearn.metrics.pairwise import rbf_kernel
from pydiffmap import diffusion_map as dm

#load geojson data
gdf = gpd.read_file("../../data/external/ward_boundaries.geojson")
gdf = gdf[gdf["LAD24NM"]=="Bristol, City of"]
gdf = gdf.rename(columns={"WD24NM":"Ward_Name"})

#merge wards
amendments={
    "St George Central" : "St George",
    "St George Troopers Hill" : "St George",
    "St George West" : "St George",
    "Hengrove and Whitchurch Park" : "Hengrove, Whitchurch Park and Stockwood",
    "Stockwood" : "Hengrove, Whitchurch Park and Stockwood",
    "Brislington East" : "Brislington",
    "Brislington West" : "Brislington",
    "Frome Vale" : "Frome Vale and Hillfields",
    "Hillfields" : "Frome Vale and Hillfields",
    "Easton" : "Easton and Lawrence Hill",
    "Lawrence Hill" : "Easton and Lawrence Hill",
    "Knowle" : "Knowle and Windmill Hill",
    "Windmill Hill" : "Knowle and Windmill Hill",
    "Hotwells and Harbourside" : "Central",
    "Redland" : "Clifton Down",
    "Central" : "Central"
}

gdf["Ward_Name"] = gdf["Ward_Name"].replace(amendments)

#merge polygons by new ward names
merged_gdf = gdf.dissolve(by="Ward_Name")

# reproject to projected CRS for accurate centroids
merged_gdf = merged_gdf.to_crs(epsg=27700)

#compute centroids from polygon
merged_gdf["centroid"] = merged_gdf.geometry.centroid

#load social capital data
df = pd.read_csv("../../data/processed/post_processing_data/merged_social_capital_scaled.csv")
df = df.drop(columns=["Unnamed: 0"])

#merge ward data with geojson
merged_gdf = merged_gdf.merge(df, on="Ward_Name")

#compute diffusion map
exclude = ["FID", "BNG_E", "BNG_N", "LONG", "LAT"]
x = merged_gdf.drop(columns = exclude).select_dtypes(include=np.number)

#compute similarity matrix
kernel = rbf_kernel(x, gamma=0.5)

#compute diffusion embedding
my_dfmap = dm.DiffusionMap.from_sklearn(n_evecs=3, epsilon="bgh")
embedding = my_dfmap.fit_transform(kernel)

#add diffusion map components
merged_gdf["DM1"] = embedding[:, 0]
merged_gdf["DM2"] = embedding[:, 1]
merged_gdf["DM3"] = embedding[:, 2]

#compute correlation between original variables and DM component
correlations = pd.DataFrame({
    "Variable" : x.columns,
    "DM1_correlation" : [merged_gdf[col].corr(merged_gdf["DM1"]) for col in x.columns],
    "DM2_correlation" : [merged_gdf[col].corr(merged_gdf["DM2"]) for col in x.columns]
})

#sort by absolute correlation strength
print("DM1:")
print(correlations.sort_values("DM1_correlation", key=abs, ascending=False).head(10))

print("DM2:")
print(correlations.sort_values("DM2_correlation", key=abs, ascending=False).head(10))

title = {
    "DM1" : "Demographic and Socioeconomic Status Gradient",
    "DM2" : "Language and Community Engagement Gradient"
}

#plot geographic diffusion components
for comp in ["DM1", "DM2"]:
    fig, ax = plt.subplots(figsize=(8, 8))

    # choose colormap and consistent range
    cmap = "viridis"
    vmin, vmax = merged_gdf[comp].min(), merged_gdf[comp].max()

    # plot the diffusion map
    merged_gdf.plot(column=comp, ax=ax, cmap=cmap, legend=False, vmin=vmin, vmax=vmax)
    merged_gdf.boundary.plot(ax=ax, color="black", linewidth=0.5)

    # add custom colorbar with labels
    sm = mplot.cm.ScalarMappable(cmap=cmap, norm=mplot.colors.Normalize(vmin=vmin, vmax=vmax))
    cbar = plt.colorbar(sm, ax=ax, orientation="vertical", fraction=0.03, pad=0.04)
    cbar.set_label(f"{comp} value (Low → High)", fontsize=12)

    ax.set_title(title[comp], fontsize=18, x=0.5)
    ax.axis("off")

    # center the figure more visually
    plt.subplots_adjust(left=0.05, right=0.88, top=0.9, bottom=0.05)
    plt.savefig(f"diffusion_map_2_{comp}.png")
    plt.show()