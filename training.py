#!/usr/bin/env python
# coding: utf-8

# In[11]:


import pandas as pd


# In[12]:


import numpy as np


# In[13]:


#EDA:exploratory data analysis
import matplotlib.pyplot as plt
import sklearn  
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error


# In[14]:


import joblib


# In[15]:


economy=pd.read_csv("india.csv")


# In[16]:


economy


# In[17]:


sum(economy['imports_pct_gdp'])


# In[18]:


sum(economy['exports_pct_gdp'])


# In[19]:


economy.drop(columns=['cpi','unemployment','capital_formation','gov_consumption'],inplace=True)


# In[20]:


economy


# In[21]:


economy['gnp']=economy['gdp_usd']+economy['imports_pct_gdp']-economy['exports_pct_gdp']


# In[22]:


economy


# In[23]:


x=economy[['year']]


# In[24]:


x


# In[25]:


y=economy[['gdp_usd']]


# In[26]:


y


# In[27]:


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,shuffle=False)


# In[28]:


x_test


# In[29]:


y_test


# In[30]:


x_train


# In[31]:


y_train


# In[32]:


model=LinearRegression()


# In[34]:


model.fit(x_train,y_train)


# In[35]:


y_predict=model.predict(x)


# In[36]:


year=2026


# In[37]:


model.predict([[year]])


# In[38]:


economy['y_predict']=model.predict(x)


# In[39]:


economy


# In[40]:


mae=mean_absolute_error(y,y_predict)


# In[41]:


mae


# In[42]:


mse=mean_squared_error(y,y_predict)


# In[43]:


mse


# In[44]:


joblib.dump(model,"economy.pkl")


# In[ ]:




