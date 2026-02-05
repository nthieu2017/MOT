QT -= gui

CONFIG += c++14 console
CONFIG -= app_bundle
CONFIG += warn_off

DEFINES += QT_DEPRECATED_WARNINGS


DESTDIR = ..

LEARN2TRACKDIR = ../../learntotrack/src
INCLUDEPATH += $$LEARN2TRACKDIR

SOURCES += \
        main.cpp \
        mtperfeval.cpp \
        $$LEARN2TRACKDIR/Hungarian.cpp 
        
HEADERS += \
    mtperfeval.h \
    $$LEARN2TRACKDIR/hungarian.h 
        
TARGET = perfeval
LIBS += -no-pie


unix {

OPENCV_INCLUDE_DIR = /usr/local/include/opencv4
INCLUDEPATH += $$OPENCV_INCLUDE_DIR
LIBS     += `pkg-config --cflags --libs opencv4`

CUDA_DIR = /usr/local/cuda
INCLUDEPATH += $$CUDA_DIR/include

LIBTORCH_DIR = /run/determined/workdir/persist/users/zj431e/libtorch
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

}
