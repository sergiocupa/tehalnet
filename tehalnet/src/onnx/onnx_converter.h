#ifndef TEHALNET_ONNX_CONVERTER_H
#define TEHALNET_ONNX_CONVERTER_H

#ifdef __cplusplus
extern "C" {
#endif


	// Modelo de dados proprio do tehalnet.
	// Aqui e so uma declaracao: a struct sera definida junto com o modelo, fora deste arquivo.
	typedef struct _TehModel TehModel;


	// Converte um arquivo .onnx para o modelo proprio do tehalnet.
	// Retorna NULL em caso de falha.
	// AINDA NAO IMPLEMENTADO: por enquanto sempre retorna NULL.
	TehModel* onnx_convert_file(const char* path_file);


#ifdef __cplusplus
}
#endif

#endif /* TEHALNET_ONNX_CONVERTER_H */
