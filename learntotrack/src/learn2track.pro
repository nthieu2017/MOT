QT -= gui

CONFIG += c++14 console
CONFIG -= app_bundle
CONFIG += warn_off

DEFINES += QT_DEPRECATED_WARNINGS
QMAKE_CXXFLAGS += -D_GLIBCXX_USE_CXX11_ABI=0

DESTDIR = ..

PIMDIR = ../../../pytorch-image-models/cpps
INCLUDEPATH += $$PIMDIR

SOURCES += \
        main.cpp \
        json_utils.cpp \
        kmedoid.cpp \
        stoer_wagner.cpp \
        fiedler_cut.cpp \
        train_tsetnet.cpp \
        validate_tsetnet.cpp \
        tsetnet_ensemble.cpp \
        tnext.cpp \
        tsformer.cpp \
        tsetnet.cpp \
        tracksetsim.cpp \
        ttrack.cpp \
        ad_utils.cpp \
        parse_train_sequence.cpp \
        motioncompensator.cpp \
        dataload_context.cpp \
        compute_object_appfeatures.cpp \
        trackvisualizer.cpp \
        average_precision.cpp\
        kmeansclst.cpp \
        siamese_model.cpp \
        siamesesimpt.cpp \
        graph_connected_components.cpp \
        perfeval.cpp \
        Hungarian.cpp \
        mresnet.cpp \
        confnet.cpp \
        $$PIMDIR/resnetv2.cpp \
        $$PIMDIR/timm_misc.cpp
        
HEADERS += \
    json_utils.h \
    kmedoid.h \
    stoer_wagner.h \
    fiedler_cut.h \
    tsetnet.h \
    tnext.h \
    tracksetsim.h \
    ttrack.h \
    ad_utils.h \
    motioncompensator.h \
    dataload_context.h \
    trackvisualizer.h \
    average_precision.h \
    kmeansclst.h \
    siamese_model.h \
    siamesesim.h \
    graph_connected_components.h \
    perfeval.h \
    hungarian.h \
    confnet.h \
    $$PIMDIR/resnetv2.h \
    $$PIMDIR/timm_misc.h
        
TARGET = learn2track
LIBS += -no-pie


unix {

OPENCV_INCLUDE_DIR = /usr/local/include/opencv4
INCLUDEPATH += $$OPENCV_INCLUDE_DIR
LIBS     += `pkg-config --cflags --libs opencv4`

CUDA_DIR = /usr/local/cuda
INCLUDEPATH += $$CUDA_DIR/include

#LIBTORCH_DIR = /run/determined/workdir/persist/users/zj431e/libtorch
LIBTORCH_DIR = /opt/conda/lib/python3.7/site-packages/torch
LIBTORCH_LIB_DIR = $$LIBTORCH_DIR/lib

INCLUDEPATH += \
            $$LIBTORCH_DIR/include \
            $$LIBTORCH_DIR/include/torch/csrc/api/include

LIBS += -Wl,-rpath,$$LIBTORCH_LIB_DIR
LIBS += $$LIBTORCH_LIB_DIR/libc10.so
LIBS += $$LIBTORCH_LIB_DIR/libtorch.so
LIBS += $$LIBTORCH_LIB_DIR/libc10_cuda.so
LIBS += -Wl,--no-as-needed $$LIBTORCH_LIB_DIR/libtorch_cpu.so
LIBS +=  $$LIBTORCH_LIB_DIR/libtorch_cuda.so

TORCHVISION_DIR = /run/determined/workdir/persist/users/zj431e/torchvis-0.8.0
INCLUDEPATH += $$TORCHVISION_DIR/include \
               /opt/conda/include/python3.7m

LIBS += -lz
}
