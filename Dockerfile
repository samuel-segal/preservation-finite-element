#Installs stable DOLFINx, and goes to root 
#FROM dolfinx/dolfinx:stable
#Installs DOLFINx-MPC, used for slip conditions
FROM ghcr.io/jorgensd/dolfinx_mpc:v0.10.1
WORKDIR /root

#Installs necessary dependencies
COPY ./requirements.txt ./requirements.txt
RUN ["python", "-m", "pip", "install", "-r", "requirements.txt"]

#Sets to real valued functions. Switch comments for complex mode
RUN ["/bin/bash", "-c", "source /usr/local/bin/dolfinx-real-mode"]
#RUN ["/bin/bash", "-c", "source /usr/local/bin/dolfinx-complex-mode"]

#Initializes JupyterLab server at port 8888
EXPOSE 8888
ENTRYPOINT ["jupyter", "lab", "--ip", "0.0.0.0", "--no-browser", "--allow-root"]
#Installs stable DOLFINx, and goes to root 
#FROM dolfinx/dolfinx:stable
#Installs DOLFINx-MPC, used for slip conditions
FROM ghcr.io/jorgensd/dolfinx_mpc:v0.10.1
WORKDIR /root

#Installs necessary dependencies
#COPY ./requirements.txt ./requirements.txt
#RUN ["python", "-m", "pip", "install", "-r", "requirements.txt"]
RUN ["python", "-m", "pip", "install", "jupyterlab", "pygmsh"]

#Sets to real valued functions. Switch comments for complex mode
RUN ["/bin/bash", "-c", "source /usr/local/bin/dolfinx-real-mode"]
#RUN ["/bin/bash", "-c", "source /usr/local/bin/dolfinx-complex-mode"]

#Initializes JupyterLab server at port 8888
EXPOSE 8888
ENTRYPOINT ["jupyter", "lab", "--ip", "0.0.0.0", "--no-browser", "--allow-root"]
