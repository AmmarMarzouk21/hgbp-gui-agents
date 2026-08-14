#!/bin/bash

docker exec shopping_admin mysql -u magentouser -pMyPassword magentodb -e "DELETE FROM ui_bookmark WHERE user_id = (SELECT user_id FROM admin_user WHERE username = 'admin');"