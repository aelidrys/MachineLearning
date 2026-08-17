import random
import math
import numpy as np



class NeuralNetwork:
    def __init__(self, hidden_layer_weights, output_layer_weights, activation_type='poly', lr=0.5):
        self.lr = lr  # learning rate
        self.hidden_layer = NeuronLayer(hidden_layer_weights, activation_type)
        self.output_layer = NeuronLayer(output_layer_weights, activation_type)

    def feed_forward(self, input):
        outputs = self.hidden_layer.feed_forward(input)
        outputs = self.output_layer.feed_forward(outputs)
        return outputs

    def compute_delta(self, target):
        # Base case rule for output layer   
        self.dE_dO_out = np.zeros(len(self.output_layer.neurons), dtype=float)
        self.dE_dO_net = np.zeros(len(self.output_layer.neurons), dtype=float)
        for i, neuron in enumerate(self.output_layer.neurons):
            self.dE_dO_out[i] = neuron.output - target[i]
            self.dE_dO_net[i] = self.dE_dO_out[i] * neuron.activation_derv()
        print(f'\tdE_dO_net = {self.dE_dO_net}')

        # Sum on neighbours formula for hidden neuron
        self.dE_dH_out = np.zeros(len(self.hidden_layer.neurons), dtype=float)
        self.dE_dH_net = np.zeros(len(self.hidden_layer.neurons), dtype=float)
        for i, neuron in enumerate(self.hidden_layer.neurons):
            self.dE_dH_out[i] = np.dot(self.dE_dO_net, self.output_layer.weights[:,i])
            self.dE_dH_net[i] = self.dE_dH_out[i] * neuron.activation_derv()
        print(f'\tdE_dH_net = {self.dE_dH_net}\n')

    def update_weights(self):
        # Update output layer
        for i, neuron in enumerate(self.output_layer.neurons):
            for j, wight in enumerate(self.output_layer.weights[i]):
                dE_dW = self.dE_dO_net[i] * neuron.input[j]
                self.output_layer.weights[i][j] = wight - dE_dW * self.lr
                new_w = self.output_layer.weights[i][j]
                print(f"\to: inputs[{j}] = {neuron.input[j]:.2f}, wight = {wight:.2f}, delta = {dE_dW:.4f}, new_w = {new_w:.4f}")
            
            
        # Update hidden layer
        for i, neuron in enumerate(self.hidden_layer.neurons):
            for j, wight in enumerate(self.hidden_layer.weights[i]):
                dE_dW = self.dE_dH_net[i] * neuron.input[j]
                self.hidden_layer.weights[i][j] = wight - dE_dW * self.lr
                new_w = self.hidden_layer.weights[i][j]
                print(f"\th: inputs[{j}] = {neuron.input[j]:.2f}, wight = {wight:.2f}, delta = {dE_dW:.4f}, new_w = {new_w:.4f}")


    def train_step(self, input, target):
        output = self.feed_forward(input)
        self.compute_delta(target)
        self.update_weights()
        return self.hidden_layer.weights, self.output_layer.weights
             


class NeuronLayer:
    def __init__(self, weights, activation_type):
        self.weights = weights
        # Consist of list of Neuron
        self.neurons = [None] * weights.shape[0]
        for i, weight in enumerate(weights):
            self.neurons[i] = Neuron(weight, activation_type)
        
            

    def feed_forward(self, inputs):
        outputs = []
        for neuron in self.neurons:
            neuron.calc_net_out(inputs)
            outputs.append(neuron.output)
            
        return outputs


class Neuron:
    def __init__(self, weights, activation_type):
        self.weights = weights
        self.activation_type = activation_type

    def calc_net_out(self, input):
        self.input = np.array(input)
        self.net = np.dot(self.weights,input)
        self.output = self.activation(self.net)

    def activation(self, net):
        if self.activation_type == 'poly':
            return net**2
        if self.activation_type == 'sigmoid':
            return 1 / (1 + np.exp(-net))

    def activation_derv(self):
        if self.activation_type == 'poly':
            return self.net*2
        if self.activation_type == 'sigmoid':
            return self.activation(self.net) * (1 - self.activation(self.net))



