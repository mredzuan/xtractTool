# General imports
from textwrap import fill, wrap
import textwrap

def wrap_text_by_paragraph(text, width=60):
    lines = text.splitlines()
    wrapped_lines = [textwrap.fill(line, width=width) for line in lines]
    return "\n".join(wrapped_lines)


# Obtain sample dataset from sklearn--------
import sklearn.datasets as skl_ds
import inspect

members = inspect.getmembers(skl_ds)

loaders_skl = []

# Filter only dataset loader functions--------
for item in members:
    name = item[0]
    value = item[1]

    if inspect.isfunction(value):
        if name.startswith("load_"):
            loaders_skl.append(name)
            
# Filter loaders based on tabular data structure---------------
loaders_tabular = ['load_breast_cancer',
                   'load_diabetes', 
                   'load_iris', 
                   'load_linnerud',  
                   'load_wine']


# Load tabular datasets as dictionary object--------------------------
data_tabular = {}

for loader_name in loaders_tabular:
    print(f"Loading dataset {loader_name}...")
    try:
        loader_fun = getattr(skl_ds, loader_name)
        data = loader_fun()
        
        data_tabular[loader_name] = data
    
    except Exception as e:
        print(f"{loader_name} could not be loaded, Error: {e}")
        
        
print(data_tabular.keys())

# Convert dataset to DataFrame--------------
import pandas as pd

# linnerud dataset----    
df_linnerud = skl_ds.load_linnerud(as_frame=True).frame

# iris dataset----
df_iris = skl_ds.load_iris(as_frame=True).frame
df_iris["species"] = df_iris["target"].apply(lambda x: data_tabular["load_iris"].target_names[x])

# breast cancer dataset----
df_breast_cancer = skl_ds.load_breast_cancer(as_frame=True).frame
df_breast_cancer["target_name"] = df_breast_cancer["target"].apply(lambda x: data_tabular["load_breast_cancer"].target_names[x])

# wine dataset----
df_wine = skl_ds.load_wine(as_frame=True).frame
df_wine["target_name"] = df_wine["target"].apply(lambda x: data_tabular["load_wine"].target_names[x])

# diabetes dataset----
df_diabetes = skl_ds.load_diabetes(as_frame=True).frame

# decode sex column to male & female
def decode_sex(value):
    if value < 0:
        return "female"
    else:
        return "male"

df_diabetes["sex_label"] = df_diabetes["sex"].apply(decode_sex)


# Get description of datasets from data_tabular dictionary transform to data frame -------

data_desc = []
for loader_name, data in data_tabular.items():
    desc = data['DESCR']
    data_desc.append({
        "dataset": loader_name,
        "n_samples": data['data'].shape[0],
        "n_features": data['data'].shape[1],
        "description": desc
    })
    
df_data_desc = pd.DataFrame(data_desc)



# Save datasets with prefix "df" to separate excel by using looping through local variables -----

# Get the data frame with prefix "df"
dataframes_to_save = {k: v for k, v in locals().items() if k.startswith("df_") and isinstance(v, pd.DataFrame)}

from pathlib import Path
import openpyxl

output_dir = Path("../Data/df_from_sklearn")
output_dir.mkdir(exist_ok=True)

for name, df in dataframes_to_save.items():
    df.to_excel(output_dir / f"{name}.xlsx", index=False)




# TEST
image_data = skl_ds.load_digits(as_frame=True)