#!/usr/bin/env bash
set -e
sudo apt-get update -y
sudo apt-get install -y docker.io docker-compose-plugin git
sudo usermod -aG docker $USER
newgrp docker || true
# Clone your fork and deploy
