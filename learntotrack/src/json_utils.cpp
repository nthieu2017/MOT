#include "json_utils.h"
#include <QFile>
#include <QJsonDocument>
#include <QJsonArray>
#include <iostream>
#include <fstream>


void get_parameter_json(QJsonObject& qobj, QString name, float& value, bool verbiage)
{
    if(!qobj[name].isNull())
    {
        value = qobj[name].toDouble();        
    }
    
    if(verbiage)
    {
        std::cout << name.toStdString() << "=" << value << std::endl;
    }
}

void get_parameter_json(QJsonObject& qobj, QString name, double& value, bool verbiage)
{
    if(!qobj[name].isNull())
    {
        value = qobj[name].toDouble();        
    }
    
    if(verbiage)
    {
        std::cout << name.toStdString() << "=" << value << std::endl;
    }
}

void get_parameter_json(QJsonObject& qobj, QString name, int& value, bool verbiage)
{
    if(!qobj[name].isNull())
    {
        value = qobj[name].toInt();        
    }
    
    if(verbiage)
    {
        std::cout << name.toStdString() << "=" << value << std::endl;
    }
}

void get_parameter_json(QJsonObject& qobj, QString name, bool& value, bool verbiage)
{
    if(!qobj[name].isNull())
    {
        value = qobj[name].toBool();        
    }
    
    if(verbiage)
    {
        std::cout << name.toStdString() << "=" << value << std::endl;
    }
}

void get_parameter_json(QJsonObject& qobj, QString name, std::string& value, bool verbiage)
{
    if(!qobj[name].isNull())
    {
        value = qobj[name].toString().toStdString();        
    }
    
    if(verbiage)
    {
        std::cout << name.toStdString() << "=" << value << std::endl;
    }
}

bool save_json(QJsonObject& obj, std::string outputjsonfile)
{
    QJsonDocument jsonDoc(obj);
    QString jsonString = jsonDoc.toJson(QJsonDocument::Indented);

    std::ofstream fsn(outputjsonfile, std::ofstream::out);

    if(fsn.is_open())
    {
        fsn << jsonString.toStdString();
        fsn.close();
        return true;
    }
    else
    {
        return false;
    }
}

bool save_json(QJsonArray& arr, std::string outputjsonfile)
{
    QJsonDocument jsonDoc(arr);
    QString jsonString = jsonDoc.toJson(QJsonDocument::Indented);

    std::ofstream fsn(outputjsonfile, std::ofstream::out);

    if(fsn.is_open())
    {
        fsn << jsonString.toStdString();
        fsn.close();
        return true;
    }
    else
    {
        return false;
    }
}

bool load_json(std::string inputjsonfile, QJsonObject& obj)
{
    QString val;
    QFile file;
    file.setFileName(QString::fromStdString(inputjsonfile));
    file.open(QIODevice::ReadOnly | QIODevice::Text);
    if(!file.isOpen())
    {
        std::cout << "could not open " << inputjsonfile << std::endl;
        return false;
    }
    val = file.readAll();
    file.close();

    QJsonDocument d = QJsonDocument::fromJson(val.toUtf8());
    obj = d.object();

    return true;
}

bool load_json(std::string inputjsonfile, QJsonArray& arr)
{
    QString val;
    QFile file;
    file.setFileName(QString::fromStdString(inputjsonfile));
    file.open(QIODevice::ReadOnly | QIODevice::Text);
    if(!file.isOpen())
    {
        std::cout << "could not open " << inputjsonfile << std::endl;
        return false;
    }
    val = file.readAll();
    file.close();

    QJsonDocument d = QJsonDocument::fromJson(val.toUtf8());
    arr = d.array();

    return true;
}

