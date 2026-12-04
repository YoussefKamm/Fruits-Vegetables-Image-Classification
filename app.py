import tensorflow as tf 
from tensorflow import keras 
from keras.models import load_model 
import streamlit as st 
import numpy as np 


model = load_model('C:\\Users\\ASUS\\Desktop\\Youssef...9\\Projects\\Image Classification-Fruits_Vegetables-DL\\Image_classify.keras') 

data_cat = ['apple', 'banana', 'beetroot', 'bell pepper', 'cabbage', 'capsicum', 'carrot', 'cauliflower', 'chilli pepper', 'corn', 'cucumber', 'eggplant', 'garlic', 'ginger', 'grapes', 'jalepeno', 'kiwi', 'lemon', 'lettuce', 'mango', 'onion', 'orange', 'paprika', 'pear', 'peas', 'pineapple', 'pomegranate', 'potato', 'raddish', 'soy beans', 'spinach', 'sweetcorn', 'sweetpotato', 'tomato', 'turnip', 'watermelon'] 

st.header('Image Classification Model')

image = st.text_input('Enter Image name', 'Felfel.jfif') 

image_load = tf.keras.utils.load_img(image,target_size=(180, 180)) 
img_arr = tf.keras.utils.array_to_img(image_load) 
img_bat = tf.expand_dims(img_arr, 0) 

predict = model.predict(img_bat)

score = tf.nn.softmax(predict) 
st.image(image) 
st.write('Veg/Fruit in image is  ' + data_cat[np.argmax(score)])
st.write('With accuracy of ' + str(np.max(score)*100))