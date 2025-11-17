import streamlit as st
import pickle
import numpy as np
import sklearn

# Load model safely (show helpful Streamlit messages if loading fails)
model = None
try:
    with open('lrmodel_sustainable.pkl','rb') as file:
        model = pickle.load(file)
except ModuleNotFoundError as e:
    st.error("A required package for the saved model is missing: {}".format(e))
    st.markdown("""Install the missing package (usually `scikit-learn`) in the environment you use to run Streamlit:

```
python -m pip install scikit-learn
```
""")
except FileNotFoundError:
    st.error("Model file `lrmodel_sustainable.pkl` not found in the project folder.")
    st.info("Place the trained model file `lrmodel_sustainable.pkl` next to `app.py`.")
except Exception as e:
    st.error(f"Error loading model: {e}")
    
# Title
st.title("Sustainability Megatron")

# User Inputs
carbon_emissions = st.number_input("Carbon emissions amount: ", min_value = 0.0, format = "%f")
energy_output = st.number_input("Energy Output: ", min_value = 0.0, format = "%f")
renewability_index = st.number_input("Index: ", min_value = 0.0, format = "%f")
cost_efficiency = st.number_input("Cost Efficiency: ", min_value = 0.0, format = "%f")

# Predict
if st.button("Predict"):
    if model is None:
        st.error("Model not loaded. Fix the errors shown above (install missing packages or provide the model file) and rerun.")
    else:
        # Prepare the inputs for prediction
        input_data = np.array([[carbon_emissions, energy_output, renewability_index, cost_efficiency]])
        prediction = model.predict(input_data)

        # Display output
        if prediction[0] == 1:
            st.success("sustainable")
        else:
            st.info("non-sustainable")
        
