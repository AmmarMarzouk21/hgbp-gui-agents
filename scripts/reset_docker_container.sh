#!/bin/bash

echo "Resetting Shopping Admin..."

docker stop shopping_admin 2>/dev/null || true
docker rm shopping_admin 2>/dev/null || true

docker run --name shopping_admin -p 7780:80 -d shopping_admin_final_0719

echo "Waiting for Magento..."
sleep 60

docker exec shopping_admin \
  /var/www/magento2/bin/magento \
  setup:store-config:set \
  --base-url="http://localhost:7780"

docker exec shopping_admin \
  mysql -u magentouser -pMyPassword magentodb \
  -e 'UPDATE core_config_data SET value="http://localhost:7780/" WHERE path="web/secure/base_url";'

docker exec shopping_admin \
  php /var/www/magento2/bin/magento \
  config:set admin/security/password_is_forced 0

docker exec shopping_admin \
  php /var/www/magento2/bin/magento \
  config:set admin/security/password_lifetime 0

docker exec shopping_admin \
  /var/www/magento2/bin/magento cache:flush

echo "Shopping Admin reset complete."

echo "Resetting login token..."

cd ~/projects/webarena
python browser_env/auto_login.py --site_list shopping_admin

echo "Login token reset complete."