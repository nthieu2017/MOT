#ifndef JSON_UTILS_H
#define JSON_UTILS_H

#include <QJsonObject>


void get_parameter_json(QJsonObject& qobj, QString name, float& value, bool verbiage=false);

void get_parameter_json(QJsonObject& qobj, QString name, double& value, bool verbiage=false);

void get_parameter_json(QJsonObject& qobj, QString name, int& value, bool verbiage=false);

void get_parameter_json(QJsonObject& qobj, QString name, std::string& value, bool verbiage=false);

void get_parameter_json(QJsonObject& qobj, QString name, bool& value, bool verbiage=false);

bool save_json(QJsonObject& obj, std::string outputjsonfile);
bool save_json(QJsonArray& arr, std::string outputjsonfile);

bool load_json(std::string inputjsonfile, QJsonObject& obj);
bool load_json(std::string inputjsonfile, QJsonArray& arr);

#endif // JSON_UTILS_H
