#import packages
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib as mplot
from sklearn.metrics.pairwise import rbf_kernel
from pydiffmap import diffusion_map as dm
import os
from functools import reduce

#load geojson data
gdf = gpd.read_file("../../../data/external/ward_boundaries.geojson")
gdf = gdf[gdf["LAD24NM"]=="Bristol, City of"]
gdf = gdf.rename(columns={"WD24NM":"ward"})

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

gdf["ward"] = gdf["ward"].replace(amendments)

#merge polygons by new ward names
merged_gdf = gdf.dissolve(by="ward")

# reproject to projected CRS for accurate centroids
merged_gdf = merged_gdf.to_crs(epsg=27700)

#compute centroids from polygon
merged_gdf["centroid"] = merged_gdf.geometry.centroid

#load unified dataset
df = pd.read_csv("../../../data/dataset unification/unified_dataset.csv")
df_latest = df.sort_values("year").drop_duplicates(subset=["ward", "feature_name"], keep="last")
#each wards becomes a row, each feature name becomes a column
df_wide = df_latest.pivot(index="ward", columns="feature_name", values="feature_value").reset_index()

#create category mapping for reference
category_mapping = df[["feature_name", "category"]].drop_duplicates()

#split into categorical pickles
output_dir = "../../../data/dataset unification/pickles"
os.makedirs(output_dir, exist_ok=True)

categories = df["category"].unique().tolist()

for cat in categories:
    #list all variable in this category
    vars_in_cat = category_mapping[category_mapping["category"]==cat]["feature_name"].tolist()

    #create dataframe for this category
    df_cat = df_wide[["ward"] + vars_in_cat]

    #save pickle
    pickle_path = os.path.join(output_dir, f"{cat}.pkl")
    df_cat.to_pickle(pickle_path)

print("pickles created:")
print(os.listdir(output_dir))

#merge unified dataset with geojson
merged_gdf = merged_gdf.merge(df_wide, left_on="ward", right_on="ward", how="left")

#compute diffusion map
exclude = ["FID", "BNG_E", "BNG_N", "LONG", "LAT", "centroid", "geometry"]
x = merged_gdf.drop(columns = exclude, errors="ignore").select_dtypes(include=np.number)

#fill missing values
x = x.fillna(0)

#compute similarity matrix
kernel = rbf_kernel(x, gamma=0.1)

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
    "DM2_correlation" : [merged_gdf[col].corr(merged_gdf["DM2"]) for col in x.columns],
    "DM3_correlation" : [merged_gdf[col].corr(merged_gdf["DM3"]) for col in x.columns]
})

#sort by absolute correlation strength
print("DM1:")
print(correlations.sort_values("DM1_correlation", key=abs, ascending=False).head(10))

print("DM2:")
print(correlations.sort_values("DM2_correlation", key=abs, ascending=False).head(10))

print("DM3:")
print(correlations.sort_values("DM3_correlation", key=abs, ascending=False).head(10))

#title = {
    #"DM1" : "Demographic, Education and Socioeconomic Gradient",
    #"DM2" : "Education, Leisure and Health Gradient",
    #"DM3": "Wellbeing and Service Access Gradient"
#}

#correlations.to_csv("diffusion_map_correlations3.csv", index=False)


#plot geographic diffusion components
# for comp in ["DM1", "DM2", "DM3"]:
#     fig, ax = plt.subplots(figsize=(8, 8))
#
#     # choose colormap and consistent range
#     cmap = "viridis"
#     vmin, vmax = merged_gdf[comp].min(), merged_gdf[comp].max()
#
#     # plot the diffusion map
#     merged_gdf.plot(column=comp, ax=ax, cmap=cmap, legend=False, vmin=vmin, vmax=vmax)
#     merged_gdf.boundary.plot(ax=ax, color="black", linewidth=0.5)
#
#     # add custom colorbar with labels
#     sm = mplot.cm.ScalarMappable(cmap=cmap, norm=mplot.colors.Normalize(vmin=vmin, vmax=vmax))
#     cbar = plt.colorbar(sm, ax=ax, orientation="vertical", fraction=0.03, pad=0.04)
#     cbar.set_label(f"{comp} value (Low → High)", fontsize=12)
#
#     #ax.set_title(title[comp], fontsize=18, x=0.5)
#     ax.axis("off")
#
#     # center the figure more visually
#     plt.subplots_adjust(left=0.05, right=0.88, top=0.9, bottom=0.05)
#     plt.savefig(f"diffusion_map_3_{comp}.png")
#     plt.show()

#plot all diffusion components
components = ["DM1", "DM2", "DM3"]

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(20, 10))
cmap = "viridis"
vmin = merged_gdf[components].min().min()
vmax = merged_gdf[components].max().max()

for i, comp in enumerate(components):
    ax = axes[i]
    merged_gdf.plot(
        column = comp,
        ax = ax,
        cmap = cmap,
        legend = False,
        vmin = vmin,
        vmax = vmax
    )
    merged_gdf.boundary.plot(ax=ax, color="black", linewidth=0.5)
    ax.set_title(comp, fontsize=14)
    ax.axis("off")

# Create a single shared colorbar
sm = mplot.cm.ScalarMappable(cmap=cmap, norm=mplot.colors.Normalize(vmin=vmin, vmax=vmax))
cbar = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.05, pad=0.05)
cbar.set_label("Diffusion component value (Low → High)", fontsize=12)

plt.tight_layout()
#plt.savefig("diffusion_map_all_components.png", dpi=300)
plt.show()