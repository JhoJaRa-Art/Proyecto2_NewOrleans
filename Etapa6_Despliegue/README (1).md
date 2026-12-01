# Etapa 6 – Despliegue del tablero

Tablero de Airbnb Nueva Orleans (Dash) desplegado en AWS con Docker. Los modelos ya vienen entrenados y se cargan desde archivos del repositorio (`.joblib` y `.keras`).

- **URL del tablero:** http://3.95.65.129:8050
- **Instancia:** EC2 `t3.small`, Amazon Linux 2023, us-east-1
- **IP pública:** 3.95.65.129 · **IP privada:** 172.31.30.108

## Cómo lanzarlo

**1. Crear la instancia EC2** (us-east-1, Amazon Linux 2023, `t3.small` o más, 30 GiB de disco). En el grupo de seguridad abre los puertos **22** (SSH) y **8050** (tablero, origen `0.0.0.0/0`).

**2. Conectarse e instalar Docker y Git** (desde *Connect → EC2 Instance Connect*):

```bash
sudo dnf install -y docker git
sudo systemctl enable --now docker
sudo usermod -aG docker ec2-user
exit
```

Vuelve a conectarte.

**3. Clonar, construir y ejecutar:**

```bash
git clone https://github.com/JhoJaRa-Art/Proyecto2_NewOrleans.git
cd Proyecto2_NewOrleans
docker build -f Etapa6_Despliegue/Dockerfile -t tablero-airbnb .
docker run -d --name tablero -p 8050:8050 --restart unless-stopped tablero-airbnb
```

**4. Abrir el tablero** en el navegador: `http://IP_PUBLICA:8050` (con `http`, no `https`).

## Verificar

```bash
docker ps               # el contenedor "tablero" debe estar Up
docker logs tablero     # sin errores
```

## Actualizar

```bash
cd ~/Proyecto2_NewOrleans
git pull
docker build -f Etapa6_Despliegue/Dockerfile -t tablero-airbnb .
docker rm -f tablero
docker run -d --name tablero -p 8050:8050 --restart unless-stopped tablero-airbnb
```

## Problemas comunes

- **`Cannot connect to the Docker daemon`:** ejecuta `sudo systemctl start docker`.
- **El navegador no abre la URL:** revisa que el grupo de seguridad tenga el puerto 8050 abierto.
- **La IP cambió:** la IP pública cambia si la instancia se detiene; usa la nueva de la consola de EC2.
