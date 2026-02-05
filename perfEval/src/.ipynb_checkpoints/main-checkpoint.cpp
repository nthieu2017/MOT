#include "mtperfeval.h"
#include <QCommandLineParser>
#include <iostream>
#include <iomanip>
#include <cmath>

int main(int argc, char *argv[])
{
    QCoreApplication app(argc, argv);

    QCommandLineParser parser;
    parser.addHelpOption();

    parser.addPositionalArgument("groundtruth_dir", "directory of groundtruth json files");
    parser.addPositionalArgument("result_dir", "directory of result json files");

    QCommandLineOption dgtOption("dgt", "use only groundtruth that are detected in the result");
    parser.addOption(dgtOption);
    
    QCommandLineOption gtvisthrOption("gtvisthr", "visibility thrshold", "value","0.6");
    parser.addOption(gtvisthrOption);
    
    QCommandLineOption idstatOption("id", "output id swaps/changes");
    parser.addOption(idstatOption);

    QCommandLineOption occOption("occ", "output occlusion stats");
    parser.addOption(occOption);
    
    QCommandLineOption skipobjerrOption("skipobjerr", "skip counting object assigment error");
    parser.addOption(skipobjerrOption);

    QCommandLineOption mafOption("maf", "output stats of missed and false alarms");
    parser.addOption(mafOption);

    QCommandLineOption detailOption("detail", "output details of each event");
    parser.addOption(detailOption);

    QCommandLineOption showgtOption("gt", "show groundtruth for the given frame");
    parser.addOption(showgtOption);

    QCommandLineOption showresOption("res", "show tracking results for the given frame");
    parser.addOption(showresOption);

    QCommandLineOption imdirOption("imdir", "directory containing image frames.", "string","");
    parser.addOption(imdirOption);

    QCommandLineOption iouOption("miniou", "min iou for matching groundtruth and result.", "valur","0.4");
    parser.addOption(iouOption);

    QCommandLineOption visOption("vis", "visualize events for the given frames.", "list of framenumbers","-1");
    parser.addOption(visOption);

    QCommandLineOption startframeOption("start", "start frame", "framenumber","-1");
    parser.addOption(startframeOption);

    QCommandLineOption endframeOption("end", "end frame", "framenumber","-1");
    parser.addOption(endframeOption);

    parser.process(app);

    const QStringList positionalArguments = parser.positionalArguments();

    if(positionalArguments.size()<2)
    {
        std::cerr << "Not enough inputs. Type \"" << std::string(argv[0]) << " --help\" for further usage information.\n";
        return 0;
    }

    MtPerfEvalOption evalopts;
    
    std::string groundtruthJSONfolder = positionalArguments[0].toStdString();    //"D:/Hieu/Boeing/project2019/TargetSearch/black car follow 2/annotations";
    std::string resJSONfolder = positionalArguments[1].toStdString();                //"D:/Hieu/Boeing/project2019/TargetSearch/black car follow 2/output/json";
    evalopts.showidstat = parser.isSet(idstatOption);
    evalopts.showoccstat = parser.isSet(occOption);
    evalopts.showdetail = parser.isSet(detailOption);
    evalopts.showmaf = parser.isSet(mafOption);
    evalopts.showgt =  parser.isSet(showgtOption);
    evalopts.showres =  parser.isSet(showresOption);
    evalopts.skipobjerr = parser.isSet(skipobjerrOption);

    std::string imdir = groundtruthJSONfolder + "/..";

    if(parser.isSet(imdirOption))
    {
        imdir = parser.value(imdirOption).toStdString().c_str();
    }

    evalopts.vis = parser.value(visOption).toStdString();
    
    if(parser.isSet(iouOption))
    {
        evalopts.iouthr = parser.value(iouOption).toDouble();
    }
    
    if(parser.isSet(startframeOption))
    {
        evalopts.start_f = parser.value(startframeOption).toInt();
    }
    
    if(parser.isSet(endframeOption))
    {
        evalopts.end_f = parser.value(endframeOption).toInt();
    }
    
    evalopts.dgtOption = parser.isSet(dgtOption);
    if(parser.isSet(gtvisthrOption))
    {
        evalopts.gtvisthrOption = true;
        //use only groundtruth with high enough visibility
        evalopts.gtvisibthr = parser.value(gtvisthrOption).toDouble();
    }

    
    MtPerfEvalRes res;
    perEval_onevid(groundtruthJSONfolder, resJSONfolder, imdir, evalopts, res);  
    
    res.print();
}
