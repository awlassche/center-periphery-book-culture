# %% Map

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# %% Load and plot the map of Denmark

dk = gpd.read_file("../data/dk.json")
ax = dk.plot(edgecolor='none', facecolor='#E9D758', figsize=(6,6))

# add cities
cities = {
  "Aarhus": (10.2108, 56.1567),
  "Aalborg": (9.9187, 57.0480),
  "Maribo": (11.5002, 54.7766),
  "Odense": (10.3883, 55.3959),
  "Thisted": (8.6949, 56.9552),
  "Viborg": (9.4020, 56.4532),
  "Ribe": (8.7717, 55.3244),
  "Slagelse": (11.3548, 55.4015),
  "Copenhagen": (12.5655, 55.6759)
}
for name,(lon,lat) in cities.items():
    if name == 'Copenhagen':
        ax.plot(lon, lat, 'o', color='#FF8552')
        ax.annotate(name, (lon,lat), xytext=(3,3), textcoords='offset points')
    else:
        ax.plot(lon, lat, 'o', color='#297373')
        ax.annotate(name, (lon,lat), xytext=(3,3), textcoords='offset points')
plt.axis('off')
plt.savefig('../figs/map_dk.pdf', bbox_inches='tight')
plt.show()
# %%
